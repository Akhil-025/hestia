"""
modules/hecate/strengths.py

What each module is good for, as Hecate sees it when several work together: a *strength* is something a task can need ("what is known
about the subject", "money that is free", "a drawing"), and its *ways* are the abilities that can deliver it, best first. When one way
fails, the next is tried, so another module steps in. tests/test_team.py checks that every way is a real ability.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from modules.hecate.intent_registry import module_for_intent


@dataclass(frozen=True)
class Way:
    """One ability that can deliver a strength."""

    intent: str
    say: str
    give: tuple = ()                    # entities as (name, text); {t} is the subject and {p} the place
    web: bool = False                   # whether the subject leaves this computer
    model: bool = False                 # whether it needs a language model, of which only one runs at a time

    @property
    def module(self) -> str:
        """Whose ability it is.

        Returns:
            str: Whose ability it is.
        """
        return module_for_intent(self.intent) or "core"

    def entities(self, topic: str, place: str = "") -> dict:
        """The request as the module gets it.

        Args:
            topic (str): The subject.
            place (str): The place. Defaults to ``''``.

        Returns:
            dict: The entities with ``raw_query``.
        """
        fill = {"t": topic, "p": place or topic}
        return {**{k: v.format(**fill) for k, v in self.give}, "raw_query": self.say.format(**fill)}


@dataclass(frozen=True)
class Strength:
    """Something a task can need."""

    id: str
    title: str
    what: str
    ways: tuple
    when: str = ""                      # words of a goal that call for it
    about: bool = False                 # whether the answer must be about the subject
    private: bool = True                # whether the answer is about you


_S = (
    Strength("workstation", "Laptop capabilities", "available laptop operations", (Way("tethys_capabilities", "what can you do on my laptop"),), r"\b(?:laptop capabilities|available laptop operations|(?:my )?(?:laptop|computer|pc) (?:ready|readiness))\b"),
    Strength("house", "Home dashboard", "current smart home overview", (Way("aeolus_dashboard", "home dashboard"),), r"\b(?:home dashboard|smart home|lights?|at home)\b"),
    Strength("devices", "Paired devices", "registered devices and availability", (Way("device_list", "list my devices"),), r"\b(?:paired devices|device list)\b"),
    Strength("alexa", "Alexa connection", "configured Alexa integration status", (Way("alexa_status", "alexa status"),), r"\balexa (?:status|connection)\b"),
    Strength("protection", "Security overview", "local protection status", (Way("soteria_status", "show my security status"),), r"\b(?:security|protection) (?:status|overview|posture)\b|\bsecure\b"),
    Strength("pantry", "Pantry", "ingredients in stock", (Way("demeter_pantry_show", "show my pantry"),), r"\b(?:pantry|food stock|groceries|ingredients)\b"),
    Strength("games", "Game results", "saved game scores", (Way("dionysus_game_scores", "show my game scores"),), r"\bmy game (?:scores|results)\b"),
    Strength("office", "Office file check", "the latest workbook change, reopened and counted", (Way("tethys_office_check", "check the last workbook change"),), r"\b(?:workbook change|changed workbook|check (?:the |my )?(?:workbook|spreadsheet))\b"),
    Strength("kitchen", "What to cook", "a meal that fits what is in stock", (Way("demeter_what_to_cook", "what can I cook"),), r"\b(?:cook|dinner|lunch|breakfast|meal)\b"),
    Strength("leisure", "Time off", "an activity that fits your day", (Way("dionysus_what_fits", "what can I do tonight that fits my day"),), r"\b(?:relax|leisure|unwind|free evening|fun tonight)\b"),
    Strength("evidence", "Evidence check", "whether your own documents support a claim", (Way("athena_verify_claim", "verify the claim that {t}", (("claim", "{t}"),), model=True),), r"\b(?:verify|fact ?check|evidence for)\b", about=True),
    # what is known
    Strength("known", "What you told me about it", "facts and notes of the user that Hestia remembers", (Way("mnemosyne_search_all", "search everything you know for {t}", (("q", "{t}"), ("own", "yes"))),), about=True),
    Strength("documents", "In your documents", "passages in the user's own papers and files", (Way("athena_search", "search documents about {t}", (("query", "{t}"),), model=True),), r"\bmy (?:documents|papers|files|library)\b", about=True),
    Strength("overview", "The basics", "an encyclopedia's summary of a subject", (Way("athena_wikipedia", "wikipedia {t}", (("q", "{t}"),), web=True), Way("prometheus_ask_web", "what is {t}", (("query", "{t}"),), web=True, model=True)), about=True, private=False),
    Strength("web", "On the web", "current facts from web pages, with sources", (Way("prometheus_ask_web", "{t}", (("query", "{t}"),), web=True, model=True), Way("prometheus_search_web", "search the web for {t}", (("query", "{t}"),), web=True)), r"\b(?:on the (?:web|internet)|online|current|latest)\b", about=True, private=False),
    Strength("papers", "Research papers", "scientific papers on a subject", (Way("athena_find_papers", "find scientific papers on {t}", (("q", "{t}"),), web=True),), r"\b(?:papers?|studies|scientific|literature)\b", about=True, private=False),
    Strength("news", "In the news", "recent headlines about a subject", (Way("prometheus_news_sources", "headlines from every source about {t}", (("q", "{t}"),), web=True),), r"\b(?:news|headlines|recent(?:ly)?)\b", about=True, private=False),
    Strength("opinions", "What people say", "what people think of a thing", (Way("prometheus_opinions", "what do people think about {t}", (("q", "{t}"),), web=True),), r"\b(?:reviews?|opinions?|people think|worth it)\b", about=True, private=False),
    # your life
    Strength("money", "Money", "what the user can spend and how the finances stand", (Way("pluto_safe_to_spend", "how much can I safely spend this month"), Way("pluto_financial_health", "how healthy are my finances")), r"\b(?:afford|money|budget|cost|price|spend|buy|loan|rent|salary|savings?|rupees|rs|under \d|pay)\b|₹"),
    Strength("time", "Free time", "when the user is free", (Way("chronos_find_free_time", "when am I free this week for 2 hours"), Way("get_agenda", "what is on my agenda today")), r"\b(?:when|free|time|schedule|calendar|week(?:end)?|busy|hours?|fit in|meet(?:ing)?)\b"),
    Strength("load", "What already presses", "deadlines, reminders and duties in the coming days", (Way("weekly_focus", "what actually needs my attention this week"), Way("oracle_collisions", "what is going to pile up in the next two weeks")), r"\b(?:busy|deadline|overwhelm\w*|workload|pressure|too much|priorit\w+|what (?:first|matters))\b"),
    Strength("goals", "Your goals", "the user's goals and whether they are on track", (Way("artemis_goal_drift", "which of my goals are off track"), Way("get_goals", "what are my goals")), r"\b(?:goals?|thesis|project|finish|habit|on track|career|semester|study|exam)\b"),
    Strength("body", "Your energy", "sleep, energy and health signals of the user", (Way("apollo_readiness", "how ready am I today"), Way("oracle_burnout_risk", "am I heading for burnout across everything")), r"\b(?:tired|energy|sleep|health|rest|burn ?out|stress\w*|exhaust\w*|fit(?:ness)?|gym|training)\b"),
    Strength("mail", "In your mail", "messages in the user's inbox", (Way("read_email", "check my mail"),), r"\b(?:e-?mails?|inbox|mails?)\b"),
    Strength("track", "How such decisions went before", "how earlier decisions of the user turned out", (Way("ares_outcome_stats", "how have my past decisions turned out"),), r"\bdecid\w+|\bdecision"),
    # thinking
    Strength("risks", "What speaks against it", "the strongest objections to a plan and cheap tests for them", (Way("ares_red_team", "red team my plan to {t}", (("topic", "{t}"),), model=True), Way("ares_analyse_risk", "analyse the risks of {t}", (("topic", "{t}"),), model=True)), r"\b(?:risk\w*|danger\w*|go wrong|safe|worr\w+|objections?)\b", about=True),
    Strength("ideas", "Ideas", "fresh ideas for something", (Way("metis_ideas", "give me 5 ideas for {t}", (("t", "{t}"),), model=True),), r"\b(?:ideas?|creative|inspir\w+|brainstorm)\b", private=False),
    Strength("names", "Names", "names or slogans", (Way("metis_slogans", "give me slogans for {t}", (("t", "{t}"),), model=True),), r"\b(?:slogans?|call it|name for)\b", private=False),
    Strength("sums", "The calculation", "a calculation, also with units", (Way("hephaestus_math", "{t}"), Way("hephaestus_wolfram", "ask wolfram {t}", web=True)), private=False),
    # places
    Strength("weather", "Weather", "the weather in a place", (Way("get_weather", "what is the weather in {p}", (("location", "{p}"),), web=True), Way("chronos_forecasts_agree", "do the forecasts agree for {p} tomorrow", (("p", "{p}"),), web=True)), r"\b(?:weather|rain|outdoors?|trip|travel|picnic|beach|hike|trek)\b", private=False),
    Strength("place", "The place", "climate, money, language and safety of a destination", (Way("charon_destination", "travel advice for {p}", web=True), Way("athena_wikipedia", "wikipedia {p}", (("q", "{p}"),), web=True)), r"\b(?:trip|travel|visit|vacation|holiday in)\b", private=False),
    # teaching
    Strength("course", "Teaching plan", "the ideas of a subject in the order they build on each other", (Way("athena_teaching_plan", "make a teaching plan for {t}", (("topic", "{t}"),), model=True),), private=False),
    Strength("again", "Another explanation", "the same idea explained in another way", (Way("metis_explain_again", "explain it in another way: {t}", (("idea", "{t}"),), model=True),), private=False),
    Strength("marking", "Judging an answer", "how right an answer in the user's own words is", (Way("metis_judge_answer", "judge my answer: {t}", model=True),)),
    # things that are made
    Strength("drawing", "Drawing", "a diagram that explains something", (Way("iris_explain_picture", "draw how {t} hangs together", (("topic", "{t}"),)), Way("orpheus_make_any", "make a mind map of {t}", model=True)), r"\b(?:diagram|draw(?:ing)?|visual(?:ly|ise|ize)?|mind ?map|flow ?chart|sketch)\b", private=False),
    Strength("voice", "Narration", "a text read aloud as a sound file", (Way("orpheus_narrate", "narrate {t}", (("words", "{t}"),)),), r"\b(?:aloud|narrat\w+|audio|listen|spoken)\b", private=False),
    Strength("file", "File", "a finished file: presentation, document, table, quiz, poster", (Way("orpheus_make_any", "make {t}", model=True), Way("metis_make_file", "make {t}", model=True)), private=False),
)
STRENGTHS = {s.id: s for s in _S}
#: Abilities that only make a new file or text of their own and change nothing that is there. The team may use them unasked, but only
#: when the goal calls for such a thing.
MAKES = frozenset("""orpheus_make_any orpheus_narrate orpheus_speak_as orpheus_make_song orpheus_make_music orpheus_make_clip orpheus_make_film orpheus_make_comic orpheus_make_picture
orpheus_make_audiobook orpheus_soundscape orpheus_write_poem orpheus_write_story iris_explain_picture metis_make_file metis_make_spreadsheet metis_generate_outline metis_draft_content
hephaestus_plot hephaestus_cad_generate hephaestus_drawing prometheus_make_website prometheus_qr_code athena_literature_review""".split())
_PERSONAL = frozenset({"mnemosyne", "pluto", "apollo", "hermes", "artemis", "chronos", "ares", "oracle", "iris", "demeter", "tethys", "soteria", "aeolus", "core", "charon"})


def called_for(goal: str) -> list[str]:
    """The strengths that the words of a goal call for.

    Args:
        goal (str): The goal.

    Returns:
        list[str]: Their names.
    """
    return [s.id for s in _S if s.when and re.search(s.when, goal, re.I)]


def is_private(intent: str) -> bool:
    """Whether what an ability answers is about you.

    Args:
        intent (str): The ability.

    Returns:
        bool: True when it may be.
    """
    for s in _S:
        if any(w.intent == intent for w in s.ways):
            return s.private
    return (module_for_intent(intent) or "core") in _PERSONAL


def others(intent: str) -> list[tuple[Strength, Way]]:
    """Who could step in for an ability.

    Args:
        intent (str): The ability that failed.

    Returns:
        list[tuple[Strength, Way]]: The other ways to the same strength.
    """
    for s in _S:
        if s.ways and s.ways[0].intent == intent and s.id not in ("file", "drawing", "sums", "course", "again", "marking"):
            return [(s, w) for w in s.ways[1:]]
    return []
