"""
core/everyday.py

The things people say every day, put into the words that an ability knows, so that "wake me up at 6:30" needs no language model. Also
two checks: whether something heard after an answer was meant for her at all, and whether a language model's choice has anything to do
with what was said.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from core import start_menu

_DAY = r"(?P<d>today|tomorrow|tonight|on \w+|this week|next week|this (?:morning|afternoon|evening)|(?:tomorrow|\w+day) (?:morning|afternoon|evening|night))"
_RULES: tuple[tuple[re.Pattern, Any], ...] = tuple((re.compile(p + r"[.!? ]*$", re.I), to) for p, to in (
    (r"(?:remind|nudge|ping|poke) me (?:about|of) (?P<w>(?=.*\b(?:(?:at|by|around) (?:\d|half|quarter|noon|midnight|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)|tomorrow|tonight|in (?:an?|\d+|half|one|two|five|ten) (?:min|hour|day|week)|(?:on|next|this) (?:mon|tues|wednes|thurs|fri|satur|sun)day|(?:this|in the) (?:morning|afternoon|evening)|on (?:the )?\d))(?!.*\b(?:every|each|daily|weekly)\b).+)", r"remind me to \g<w>"),
    (r"(?:nudge|ping|poke) me (?P<w>(?:to|at|in|on|when) .+)", r"remind me \g<w>"),
    (r"(?:my |the )?(?:scales?|weighing scale)(?: has)? (?:showed|shows|said|says|read|reads) (?P<n>\d{2,3}(?:\.\d+)?)(?: ?(?:kg|kgs|kilos?))?(?P<w>(?: (?:today|this morning|tonight))?)", r"I weigh \g<n> kg\g<w>"),
    (r"where (?:did|has|have|does) (?:all )?(?:of )?my money (?:go|gone|went|been going)(?: (?:lately|recently|this month|to))?", "show me my spending report"),
    (r"what (?:have i got|do i have|i have|'s) lined up(?: (?:for )?today)?", "what's on my plate today"),
    # the day
    (r"(?:what(?:'s| is) (?:my|the) (?:plan|schedule)|what(?:'s| is) (?:in|on) (?:my|the) schedule|what do i have(?: on| planned| going on)?|do i have anything(?: on)?)(?: (?:for )?(?:today|now|right now))?", "what's on today"),
    (r"(?:what(?:'s| is) (?:my|the) (?:plan|schedule)|what(?:'s| is) (?:in|on) (?:my|the) schedule|what do i have(?: on| planned| going on)?) (?:for )?tomorrow", "what is on my agenda tomorrow"),
    (r"what(?:'s| is) the date(?: today)?|today'?s date", "what day is it"),
    # alarms and timers
    (r"(?:wake me(?: up)?|(?:set|put|make)(?: me)? an? alarm|alarm)(?: for)? ?(?P<t>(?:tomorrow |every day |daily )?(?:at |for )?\d{1,2}(?:[:. ]\d{2})? ?(?:am|pm|a\.m\.|p\.m\.|o'?clock)?(?: (?:tomorrow|every day|daily|in the morning|tonight))?)", r"remind me to wake up at \g<t>"),
    # meetings
    (r"(?:plan|schedule|set up|arrange|book|add|create|fix)(?: me)? (?:a |an )?(?P<k>meeting|call|appointment) (?:with |for me with )(?P<p>[\w .']+?) (?P<t>(?:on |at |tomorrow|today|next |this |\d).+)", r"create an event \g<t> called \g<k> with \g<p>"),
    (r"(?:plan|schedule|set up|arrange|book|add|create|fix)(?: me)? (?:a |an )?(?P<k>meeting|call|appointment)(?: for me)? (?P<t>(?:on |at |tomorrow|today|next |this |\d).+)", r"create an event \g<t> called \g<k>"),
    # money
    (r"(?:what(?:'s| is) )?(?:the )?(?:dollar|usd) (?:to|in) (?:rupees?|inr)(?: rate)?(?: today| now)?|(?:what(?:'s| is) )?(?:the )?dollar rate(?: today| now)?", "convert 1 USD to INR"),
    (r"(?:what(?:'s| is) )?(?:the )?(?:euro|eur) (?:to|in) (?:rupees?|inr)(?: rate)?(?: today| now)?", "convert 1 EUR to INR"),
    # notes
    (r"(?:make a |take a )?note(?: down)? that (?P<w>.{4,})|(?:write|jot) down (?:that )?(?P<w2>(?!this\b|it\b|to\b|a\b|an\b|me\b|the\b).{4,})", r"take a note: \g<w>\g<w2>"),
    # the laptop
    (r"(?:please )?(?:create|make|add) (?:a )?(?P<p>desktop|documents|downloads) folder (?:called|named) (?P<n>.+)", r"create folder called \g<n> on \g<p>"),
    # films and food
    (r"(?:(?:can you )?(?:give|tell|show)(?: me)? (?:a |some |your )?(?:recommendations?|suggestions?) (?:for|of|on)|(?:suggest|recommend)(?: me)?|what) (?:a |an |some |the )?(?:good |rights? |nice )?(?:movies?|films?)(?: (?:to watch|for tonight|tonight|should i watch))*", "recommend a movie for tonight"),
    # the start and the end of the day
    (r"good morning(?: hestia)?|(?:give me |read me )?(?:my |the )?morning (?:brief(?:ing)?|report|update)", "prepare my day"),
    (r"(?:give me |read me )?(?:my |the )?(?:evening|night|end of day) (?:brief(?:ing)?|report|update)", "give me my evening review"),
    # small things
    (r"translate (?P<w>.+?) (?:to|into|in) (?P<l>hindi|marathi|telugu|tamil|kannada|malayalam|bengali|gujarati|punjabi|urdu|english|french|german|spanish|japanese)", r"how do you say \g<w> in \g<l>"),
    (r"(?:i (?:went to|hit|did) (?:the )?gym|i worked out)(?: today)?", "log my workout today"),
    (r"(?:please )?(?:back ?up) (?:hestia|yourself|everything|(?:all )?my data|your (?:data|memory))(?: now| please)?|(?:make|take|create|do) (?:a )?back ?up(?: of (?:hestia|yourself|everything|my data))?(?: now)?", "make an encrypted backup"),
    (r"(?:make|create|plan|give|prepare)(?: me)? (?:a |my )?(?:study|revision) (?:time ?table|schedule)(?: for (?:my |the )?(?P<s>(?!.*\b(?:until|till|by|before|tomorrow|today)\b)[\w .&-]+?))?(?P<h>,? (?:with|of) \d{1,2} hours?)?", lambda m: f"plan my study week{' for ' + m['s'] if m['s'] else ''}{m['h'] or ''}"),
    (r"(?:make|create|plan|give|prepare)(?: me)? (?:a |my )?(?:study|revision) (?:time ?table|schedule|plan) for (?:my |the )?(?P<s>[\w .&-]+?)(?: exam)? (?:until|till|before|by) (?:the )?(?P<d>.+)", r"make a study plan for \g<s> by \g<d>"),
    (r"(?:track|start|add)(?: (?:a|my))?(?: new)? habit(?: of| called)? (?P<w>.+)", r"add habit \g<w>"),
))

#: Requests whose ability is certain, with the words that it understands best; empty keeps yours.
_CERTAIN: tuple[tuple[re.Pattern, str, str], ...] = tuple((re.compile(p + r"[.!? ]*$", re.I), i, to) for p, i, to in (
    (r"(?:delete|remove|cancel) (?:the |my )?(?P<w>(?!(?:the|my|a|this|that|last|next|all)\b).+?) (?:reminder|alarm)", "cancel_reminder", r"cancel the \g<w> reminder"),
    (r"(?:cancel|stop|delete|end) (?:the |my )?timer", "chronos_timer", "cancel my timer"),
    (r"(?:how much |what(?:'s| is) (?:my |the )?)(?:storage|disk space|space)(?: (?:do i have|is|have i got))?(?: left| free)?(?: on (?:my|this|the) (?:laptop|pc|computer))?", "tethys_inspect", "how much disk space do i have"),
    (r"(?:check|show|read|open|see)(?: me)? (?:my |the )?(?:e-?mails?|mails?|inbox|gmail)(?: (?:notifications?|now|please))?|(?:any|do i have(?: any)?|have i got(?: any)?) (?:new |unread )?(?:e-?mails?|mails?)", "read_email", ""),
    (r"(?:what(?:'s| is| are)?|show|check|read|open|see)(?: me)?(?: (?:on|in))?(?: my| the)? (?:calendar|schedule|meetings|appointments)(?! (?:load|notes|brief|link|connect|settings))(?: do i have)?(?: (?:like|for|on|this|next|today|tomorrow|\w+day)\b.{0,30})?|(?:do i have|have i got) (?:any|an?) (?:meetings?|appointments?|events?)(?: .{0,30})?", "list_events", ""),
    (r"(?:clear|empty|wipe) (?:my |the )?(?:calendar|schedule)(?: .{0,30})?|cancel (?:all|everything|all my (?:meetings|appointments|events))(?: .{0,30})?", "delete_events", ""),
    (r"(?!.*: )(?:add|put|enter|write) (?!(?:this|it|that|the (?:event|meeting|interview|date|mail|email))\b(?: (?:from|in) .*)? (?:to|in|into|on)\b).+ (?:to|in|into|on) (?:my |the )?(?:google )?(?:calendar|schedule)\b.*", "create_event", ""),
    (r"(?!.*: )(?!.*\b(?:slot|to.?do|todoist|remind(?:er)?|notes?|tasks?|template|email|mail|brief|load|agenda|minutes of|room|free time|best time)\b)(?:please )?(?:schedule|plan|set up|arrange|book|add|create|put|make) (?:me )?(?:an? |my |the )?(?:.{0,40}\b)?(?:meeting|appointment|event|interview|viva)\b.*", "create_event", ""),
    (r"(?:do i need|should i (?:take|carry|bring)) an? (?:umbrella|raincoat)(?: today)?", "get_weather", "what is the weather today"),
    (r"(?:how(?:'s| is)|what(?:'s| is)|show(?: me)?) my budget(?: doing| like)?(?: this month)?", "pluto_budget_status", "how is my budget doing"),
    (r"(?:did i do|have i done|show(?: me)?) my habits(?: today)?", "list_habits", "list my habits"),
    (r"(?:best|good|top) (?P<w>[\w ]{3,30}?) (?:places?|restaurants?|spots?) (?:near me|nearby|around here)", "dionysus_find_restaurant", r"any good \g<w> places nearby"),
    (r"(?:find|where is|where's|open|locate) my (?P<w>resume|cv|thesis|report|certificate|marksheet|project report)(?: file| document)?", "athena_find_anywhere", r"search my whole laptop for \g<w>"),
    (r"find (?:the |a )?(?:file|document) (?:called|named) (?P<w>.+)", "athena_find_anywhere", r"search my whole laptop for \g<w>"),
    (r"call (?P<w>(?!it\b|me\b|this\b|that\b|the\b|a\b|off\b|back\b)[\w.']+(?: [\w.']+)?)(?: now| please)?", "phone_do", r"call \g<w>"),
    (r"(?:what|which(?: topics?| cards?)?) (?:should|do|must|can) i (?:need to |have to )?(?:revise|review)(?: (?:today|now|next|tonight))?|(?:what(?:'s| is)|anything) (?:left )?to (?:revise|review)(?: today| now)?", "review_study", "what's due for review today"),
    (r"how (?:long|much|many hours) (?:did|have) i (?:study|studied|been studying|focus|focused|focussed)(?: (?:today|this week|so far|yesterday))*", "focus_stats", ""),
    (r"(?:split|divide) (?:₹|rs\.? ?)?[\d,.]+k? ?(?:rupees )?(?:between|among|amongst|by|across|into|with) \d{1,2}(?: of us| people| persons?| friends| ways)?(?: for .{2,40})?", "pluto_split_bill", ""),
    (r"(?:forecast|predict|estimate|project) (?:my |the )?(?:expenses?|spending|spends?)(?: (?:for |of )?(?:the )?(?:next|this|coming) (?:week|month|\d+ days))?|(?:how much|what) will i spend (?:the )?(?:next|this) (?:week|month)", "pluto_forecast_spending", ""),
    (r"(?:check|correct|fix) (?:the |my )?(?:grammar|spelling|english)(?: (?:of|in|for) (?:this|the following)(?: (?:sentence|text|paragraph))?)?\s*[:,-]\s*.{3,}", "metis_correct_text", ""),
    (r"(?:how (?:did|have) i (?:use|used|spent? (?:my )?time on)|what (?:did|have) i (?:do|done) on|how much (?:did|have) i used?) (?:my |the |this )?(?:laptop|computer|pc)(?P<w>(?: (?:today|yesterday|this week))?)", "tethys_app_time", r"my laptop usage\g<w>"),
    (r"who are you|what are you|what(?:'s| is) your name", "chat", ""),
    (r"help(?: me)?|what are your (?:features|abilities)|show(?: me)? (?:your |all )?features", "agent_abilities", "what can you do"),
))

#: "Open" and nothing but a program: the usual ones, and whatever this computer has.
_OPEN = re.compile(r"(?:open|launch|start)(?: up)?,? (?:the |my )?(?P<w>[\w+#. -]{2,40}?)(?: app| application| program)?['\"`.!? ]*", re.I)
_PROGRAMS = re.compile(r"(?:google )?chrome|(?:microsoft )?edge|firefox|brave|notepad|calculator|paint|spotify|whatsapp|telegram|discord|youtube|gmail|chatgpt|github|(?:microsoft |ms )?(?:word|excel|powerpoint|teams|outlook|onenote)|vlc|zoom|steam|vs ?code|visual studio code|file explorer|task manager|"
                       r"(?:windows )?terminal|powershell|command prompt|camera|snipping tool|solidworks|autocad|ansys(?: workbench)?|matlab|fusion(?: 360)?|blender|paraview|obsidian|zotero|notion|anki|libreoffice(?: \w+)?|adobe (?:acrobat|reader)|photos|clock", re.I)

#: How a request begins. Something heard after an answer has to begin so, name her, or be known word for word.
_BEGINS = re.compile(r"^\W*(?:(?:and|also|then|now|ok(?:ay)?|please|yes|no|hey|can you|could you|would you|will you|i want (?:you )?to|i need (?:you )?to|let'?s) )*"
                     r"(?:hestia\b|what|what's|who|whose|when|where|why|how|which|is there|is it|are there|do i|did i|am i|do you|can i|should i|tell|show|give|open|close|play|pause|stop|start|set|turn|switch|add|put|make|create|write|read|find|search|look up|check|call|ring|message|text|send|"
                     r"remind|remember|note|take|cancel|delete|remove|log|track|explain|translate|convert|calculate|compare|summari[sz]e|recommend|suggest|book|plan|schedule|wake|snooze|mark|mute|unmute|lock|increase|decrease|repeat|continue|go on|skip|next|undo|more|again|quiz|teach|help|"
                     r"mujhe|kya|kal|aaj|batao|karo|band|chalu)\b", re.I)
#: Words that say nothing about the subject.
_EMPTY = frozenset("the and for that this with you your have has had can could would will shall please hestia from about into what when where who how why which are was were been being did does done not but its it's there here then than just now today some any all one two out off get got let say said tell give want need like know go going make take me my mine our is it to of on in at by an be do so if or as up we us he she they them his her".split())


def known_as(text: str) -> Optional[str]:
    """An everyday request in the words an ability knows.

    Args:
        text (str): The request.

    Returns:
        Optional[str]: The other wording, or None when no rule fits.
    """
    t = _bare(text)
    if not t or len(t) > 200:
        return None
    for rule, to in _RULES:
        if m := rule.fullmatch(t):
            said = " ".join((to(m) if callable(to) else m.expand(to)).split())
            if said.startswith("remind me to wake up"):                            # nobody asks to be woken at half past six in the evening without saying so
                said = re.sub(r"(?<!\d)([4-9]|1[01])((?:[:. ]\d{2})?)(?! ?(?:am|pm|a\.m|p\.m|\d)|[:.]\d)(?: o'?clock)?(?= |$)(?!.*(?:tonight|evening))", r"\1\2 am", said, count=1).replace(" in the morning", "")
            said = re.sub(r"\bat (?=(?:at|for|tomorrow|every|daily)\b)", "", said)
            return None if said.lower() == t.lower().rstrip(".!? ") else said
    return None


def _bare(text: str) -> str:
    """A request without her name and without courtesies before it.

    Args:
        text (str): The request.

    Returns:
        str: The rest, with single spaces.
    """
    return re.sub(r"^(?:(?:hey |ok )?hestia[, ]+)?(?:(?:please|can you|could you|will you) )*", "", " ".join((text or "").replace("’", "'").split()), flags=re.I)


def certain(text: str) -> Optional[dict[str, Any]]:
    """The ability for a request that can only mean one thing.

    Args:
        text (str): The request.

    Returns:
        Optional[dict[str, Any]]: ``intent`` and ``text``, the words to give it; None when no rule fits.
    """
    t = _bare(text)
    if not t or len(t) > 200:
        return None
    if (m := _OPEN.fullmatch(t)) and (_PROGRAMS.fullmatch(m["w"]) or start_menu.known(m["w"])):
        return {"intent": "hephaestus_open_app", "text": f"open {m['w']}"}
    return next(({"intent": i, "text": " ".join(m.expand(to).split()) or text} for rule, i, to in _CERTAIN if (m := rule.fullmatch(t))), None)


def meant(text: str) -> bool:
    """Whether words that were heard without her name sound like a request, and not like people talking in the room.

    Args:
        text (str): What was heard.

    Returns:
        bool: True for a request.
    """
    words = (text or "").split()
    return bool(words) and len(words) <= 40 and (_BEGINS.match(text) is not None or len(words) <= 5 and re.match(r"\W*(?:and|or|also|but)\b.*\?", text, re.I) is not None)


def _stems(text: str) -> set[str]:
    """The telling words of a text, cut to their beginnings.

    Args:
        text (str): Any text.

    Returns:
        set[str]: The beginnings.
    """
    return {w[:5] if len(w) > 5 else w.rstrip("s") for w in re.findall(r"[^\W\d_]{3,}", text.lower()) if w not in _EMPTY}


def supported(text: str, intent: str, examples: Iterable[str]) -> bool:
    """Whether a request shares at least one telling word with an ability that a language model chose for it.

    Args:
        text (str): The request.
        intent (str): The chosen ability.
        examples (Iterable[str]): How people ask for that ability.

    Returns:
        bool: False when nothing in the request speaks for it.
    """
    said = _stems(text)
    return bool(said & (_stems(intent.replace("_", " ")).union(*(_stems(e) for e in examples))))
