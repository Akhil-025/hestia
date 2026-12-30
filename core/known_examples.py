"""
core/known_examples.py

Requests Hestia already knows the answer to: the labelled examples in ``config/nlu_examples.yaml``.

They used to serve only as hints in the language model's prompt. A small model still got many of them wrong ("red team
my plan ..." became a career ranking) and took five to twenty seconds over each. So a request that *is* one of the
examples, or differs from it only in its numbers, now gets the example's intent and entities at once, without a model.

``KnownExamples.find``
    The intent and entities, or None.
``NEEDS_ENTITIES``
    Intents whose module can't read the values out of the sentence itself. An alias or the trained classifier supplies
    only the intent, so for these the values must come from an example or from the language model.
``Speller``
    Repairs misspelt words, using the words of the examples as its dictionary, for working out what is meant.
"""
from __future__ import annotations

import copy
import difflib
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_WS = re.compile(r"\s+")

#: Found by running every example of an aliased intent with and without its entities (tests/test_known_examples.py).
NEEDS_ENTITIES = frozenset({
    "pause_habit", "resume_habit", "ares_schedule_review", "ares_record_outcome", "apollo_log_weight", "apollo_log_meal",
    "pluto_log_expense", "pluto_emi_calculator", "pluto_compare_tax_regimes", "pluto_retirement_plan", "pluto_doubling_time",
    "pluto_rent_vs_buy", "pluto_esop_tax", "pluto_capital_gains_other", "pluto_can_i_afford", "pluto_credit_loss",
    "pluto_dupont_analysis", "pluto_altman_z", "pluto_roic_wacc", "pluto_fcf_analysis", "pluto_earnings_quality",
    "pluto_wealth_simulation",
})
#: Their example leans on the conversation before it, so the same words can mean something else next time.
_CONTEXTUAL = frozenset({"update_last_event", "answer_quiz", "clarify_intent", "report_mistake"})


def _key(text: str) -> str:
    """A request without capitals, closing punctuation and quotes.

    Args:
        text (str): The request.

    Returns:
        str: What is compared.
    """
    t = (text or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    return _WS.sub(" ", t).strip().strip("\"").rstrip(" ?.!").strip()


def _number(text: str) -> Optional[float]:
    """Read a plain number.

    Args:
        text (str): Such as ``"1,200"``.

    Returns:
        Optional[float]: The number, or None.
    """
    try:
        return float(text.replace(",", "").rstrip("."))
    except ValueError:
        return None


#: Words people often misspell in requests; the examples hold some of them too seldom to learn from.
_EVERYDAY = frozenset("""weather temperature tomorrow yesterday today tonight morning evening afternoon minutes minute hours hour monday tuesday wednesday thursday friday saturday
sunday january february march april june july august september october november december reminder remind calendar schedule meeting appointment message email groceries expense restaurant
recommend translate summarise summarize calculate convert password security computer laptop battery bedroom kitchen lights medicine exercise calories breakfast lunch dinner birthday
holiday flight itinerary document search photos picture music favourite""".split())


#: The examples in use, set by the understanding when it starts; None before.
current: Optional["KnownExamples"] = None


class KnownExamples:
    """The examples, by their words and by their words without numbers."""

    def __init__(self, examples: Iterable[dict]) -> None:
        """Index the examples.

        Args:
            examples (Iterable[dict]): Each with ``utterance``, ``intent`` and ``entities``.
        """
        exact: dict[str, list[dict]] = defaultdict(list)
        shape: dict[str, list[dict]] = defaultdict(list)
        self._bearing: set[str] = set()
        self._by_intent: dict[str, list[dict]] = defaultdict(list)
        for e in examples:
            if not e.get("utterance") or e.get("section") == "alias":
                continue
            self._by_intent[e["intent"]].append(e)
            if e.get("entities"):
                self._bearing.add(e["intent"])
            if e["intent"] in _CONTEXTUAL:
                continue
            k = _key(e["utterance"])
            exact[k].append(e)
            if _NUM.search(k):
                shape[_NUM.sub("#", k)].append(e)
        # Two readings of the same words: leave it to the model, which sees the conversation.
        self._exact = {k: v[0] for k, v in exact.items() if len({x["intent"] for x in v}) == 1}
        self._shape = {k: v[0] for k, v in shape.items() if len({x["intent"] for x in v}) == 1}

    def __len__(self) -> int:
        """How many requests are known.

        Returns:
            int: The number.
        """
        return len(self._exact)

    def bears_entities(self, intent: str) -> bool:
        """Whether an example of the intent carries values.

        Args:
            intent (str): What the request is about, such as ``chronos_set_reminder``.

        Returns:
            bool: True if so.
        """
        return intent in self._bearing

    def of(self, intent: str, limit: int = 6) -> list[dict]:
        """Examples of one intent, those with values first.

        Args:
            intent (str): What the request is about, such as ``chronos_set_reminder``.
            limit (int): How many. Defaults to ``6``.

        Returns:
            list[dict]: The examples.
        """
        return sorted(self._by_intent.get(intent, []), key=lambda e: not e.get("entities"))[:limit]

    def find(self, text: str) -> Optional[tuple[str, dict]]:
        """The intent and entities of a known request.

        Args:
            text (str): The request.

        Returns:
            Optional[tuple[str, dict]]: Both, or None. The entities are a copy.
        """
        k = _key(text)
        hit = self._exact.get(k)
        if hit is not None:
            return hit["intent"], copy.deepcopy(hit.get("entities") or {})
        said = _NUM.findall(k)
        hit = self._shape.get(_NUM.sub("#", k)) if said else None
        if hit is None:
            return None
        ents = self._with_numbers(hit, said)
        return None if ents is None else (hit["intent"], ents)

    @staticmethod
    def _with_numbers(example: dict, said: list[str]) -> Optional[dict]:
        """An example's entities with the numbers of this request in place of its own.

        Args:
            example (dict): An example sentence.
            said (list[str]): The numbers in the request, in order.

        Returns:
            Optional[dict]: The entities, or None when it isn't certain which number goes where.
        """
        own = [_number(n) for n in _NUM.findall(_key(example["utterance"]))]
        if len(own) != len(said):
            return None
        out: dict[str, Any] = {}
        for name, value in (example.get("entities") or {}).items():
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                return None
            found = _NUM.findall(str(value))
            if not found:
                if re.search(r"\d", str(value)):                    # "16:00" from "4 pm", "M10": not a plain copy
                    return None
                out[name] = value
                continue
            text = str(value)
            for n in found:
                at = [i for i, x in enumerate(own) if x == _number(n)]
                if len(at) != 1:                                    # it was worked out from the words, or stands there twice
                    return None
                text = text.replace(n, "\0" + said[at[0]].rstrip(",") + "\0", 1)
            text = text.replace("\0", "")
            num = _number(text)
            out[name] = (int(num) if num == int(num) else num) if isinstance(value, (int, float)) and num is not None else text
        return out


class Speller:
    """Repairs misspelt words. Only for finding out what is meant: your own words are what gets saved."""

    def __init__(self, texts: Iterable[str]) -> None:
        """Learn the words.

        Args:
            texts (Iterable[str]): Requests that are spelt correctly.
        """
        counts = Counter(w for t in texts for w in re.findall(r"[a-z]{2,}", t.lower()))
        self._counts = counts
        # Only words used often are corrected to: a rare one is as likely to be a name.
        self._common = {w: n for w, n in counts.items() if (n >= 4 or n >= 2 and len(w) >= 6) and len(w) >= 3}
        for w in _EVERYDAY:
            self._common[w] = max(self._common.get(w, 0), 10)
        self._by_first: dict[str, list[str]] = defaultdict(list)
        for w in self._common:
            self._by_first[w[0]].append(w)
        self._by_length: dict[int, list[str]] = defaultdict(list)
        for w in self._common:
            self._by_length[len(w)].append(w)

    def _one_slip(self, word: str) -> str:
        """A common word that is one missing, extra, wrong or swapped letter away, wherever it stands.

        Args:
            word (str): One lower-case word of four letters or more.

        Returns:
            str: The word used most often, or "".
        """
        found = []
        for n in (len(word) - 1, len(word), len(word) + 1):
            for w in self._by_length.get(n, ()):
                i = next((k for k, (a, b) in enumerate(zip(w, word)) if a != b), min(len(w), len(word)))
                if len(w) == n == len(word):
                    ok = w[i + 1:] == word[i + 1:] or w[i:i + 2] == word[i:i + 2][::-1] and w[i + 2:] == word[i + 2:]
                else:
                    longer, shorter = (w, word) if len(w) > len(word) else (word, w)
                    ok = longer[i + 1:] == shorter[i:]
                if ok:
                    found.append(w)
        return max(found, key=lambda w: (w[0] == word[0], self._common[w])) if found else ""

    def _fix(self, word: str) -> str:
        """The word that is meant.

        Args:
            word (str): One lower-case word.

        Returns:
            str: The correction, or the word itself.
        """
        if len(word) < 3 or word in self._counts or word in _EVERYDAY:
            return word
        near = [w for w in self._by_first.get(word[0], []) if abs(len(w) - len(word)) <= 2]
        same = [w for w in near if sorted(w) == sorted(word)]                   # two letters swapped: "teh"
        if same:
            return max(same, key=lambda w: self._common[w])
        if len(word) >= 4 and (slip := self._one_slip(word)):
            return slip
        if len(word) < 5:
            return word
        best = difflib.get_close_matches(word, near, n=1, cutoff=0.82)
        return best[0] if best else word

    def correct(self, text: str) -> str:
        """The request with its misspelt words repaired.

        Args:
            text (str): The request.

        Returns:
            str: The repaired request; the same text when nothing had to change.
        """
        return re.sub(r"(?<![\w/@.\\-])[a-z]{3,}(?![\w/@\\-]|\.\w)", lambda m: self._fix(m[0]), (text or "").lower())
