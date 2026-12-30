"""
modules/apollo/aid_skills.py

When something is wrong: first aid step by step, what symptoms mean for how fast you need help, the emergency card, and an
answer for the worst hours. All of it works without the internet and without the language model.
"""
from __future__ import annotations

import html
import re
from datetime import date
from typing import Any

from core.request_origin import is_guest
from core.skills import Skills, listed, plural
from core.urgent import emergency, is_overdose
from modules.apollo import aid, body
from modules.apollo.care_skills import file_

SKILLS = Skills("apollo")
_THEY = r"(?:someone|somebody|a (?:man|woman|person|child|baby|friend)|he|she|they|i|my \w+|the baby|a kid)"

_DARK = r"(?:kill(?:ing)? myself|end(?:ing)? (?:my life|it all)|want(?:ed)? to die|wanna die|wish i (?:was|were) dead|better off dead|commit suicide|suicidal|(?:want to|going to|gonna|about to|keep|thinking of|thinking about|urge to|been) (?:hurt|hurting|cut|cutting|harm|harming) myself|self[- ]harm|don'?t want to (?:live|be alive|exist)(?: anymore)?|no reason to live|marna chahta|marna chahti|mar jana chahta|mar jaana chahta|jeena nahi chahta|jeena nahi chahti)"


@SKILLS.add("apollo_support", rf"(?P<w>(?=.*{_DARK}).*\b(?:i|i'm|i've|im|me|my|mujhe|main|mai)\b.*{_DARK}.*|{_DARK}.*)", r"(?P<h>(?:i feel|i'm feeling|i am) (?:hopeless|worthless|empty|like a burden|so alone|completely alone)(?: .*)?|i (?:can't|cannot) (?:go on|take (?:it|this) any ?more|do this any ?more))",
            check=lambda m: not re.search(r"\b(?:cut|hurt)(?:ting)? myself (?:while|when|with (?:a |the )?(?:knife|paper|razor) (?:while|shaving|cooking)|shaving|cooking|on)\b|\b(?:my hair|dye|movie|film|song|book|novel|character|essay|research)\b", m.get("w") or "", re.I))
def support(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Answer someone who doesn't want to go on: take it seriously, ask, and name people who help day and night.

    Say, for example: "I feel hopeless".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` or ``h``, the words.

    Returns:
        tuple[str, dict]: The answer. Nothing is stored.
    """
    if m.get("h"):
        return (f"I'm sorry it's this heavy right now. Thank you for saying it. Are you also thinking about ending your life? If so, please call Tele-MANAS now: {aid.MIND}, free, day and night, in many Indian languages.\n"
                "If not: who could you call or sit with today? You don't have to explain everything; \"I'm not doing well, can you stay with me for a bit\" is enough. The same number is there for you too, for any kind of distress."), {"urgent": False}
    return ("I'm really glad you told me, and I'm taking it seriously. You don't have to get through this moment alone.\n"
            f"Please talk to a person right now: Tele-MANAS, {aid.MIND} (or 1800 891 4416), free, day and night, in many Indian languages. If you are in danger at this moment, call {aid.EMERGENCY}.\n"
            "Are you safe right now? Is there anything near you that you could hurt yourself with? If so, please put distance between it and you, or go to where other people are.\n"
            "Is there someone you trust who could come over or stay on the phone with you? I can help you write to them; two lines are enough."), {"urgent": True}


@SKILLS.add("apollo_first_aid", r"(?:show |give |read )?(?:me )?(?:the )?first aid(?: (?:steps|help))?(?: (?:for|in|with|when|if) (?P<w>.+))?", r"(?:how (?:do i|to|can i) |show me (?:how to )?)(?P<w2>(?:do |give |perform )?cpr|help (?:someone|somebody|a person).+|(?:treat|stop|save) .+)", r"what (?:do i do|to do|should i do|can i do) (?:if|when|for|in case of|with|about) (?P<w3>.+)", rf"(?:help[,!.: ]+|emergency[,!.: ]+|quick[,!.: ]+)*(?P<w4>{_THEY}(?:'s|'re|'m)? .+?)(?:[,.!;]? (?:what (?:do|should) i do|help(?: me)?|what now))?", r"(?P<w5>(?:a )?(?:snake|dog|cat|monkey|scorpion|bee|wasp) (?:bit|stung|has bitten) (?:me|him|her|my .+|someone))",
            check=lambda m: not (m.get("w2") or m.get("w3") or m.get("w4") or m.get("w5")) or _first(m))
def first_aid(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What to do until help comes, in short steps.

    Say, for example: "first aid for burns".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` what happened.

    Returns:
        tuple[str, dict]: The steps, the emergency numbers first when they are needed.
    """
    w = next((m[k] for k in ("w", "w2", "w3", "w4", "w5") if m.get(k)), "")
    a = aid.topic(w) if w else None
    if a is None or a[0] == "choking":                                     # "my baby is choking" may stand outside the matched part
        a = aid.topic(text) or a
    if is_overdose(text):
        a = next(x for x in aid.AID if x[0] == "poison")
    if a is None and emergency(text):
        return f"This sounds like an emergency. Call {aid.EMERGENCY} now, or {aid.AMBULANCE} for an ambulance, and stay with the person. Tell me what happened, such as \"he isn't breathing\", and I give you the steps.", {"topic": "", "urgent": True}
    if a is None:
        return f"I have steps for: {listed([x[1].lower() for x in aid.AID])}. Say \"first aid for burns\". Emergency: {aid.EMERGENCY}, ambulance {aid.AMBULANCE}, poison centre {aid.POISON}. They are also on /apollo, which opens without the internet once you have visited it.", {"topics": [x[0] for x in aid.AID]}
    _, title, _, now, steps, never = a
    head = f"{title.upper()}." + (f" Call {aid.EMERGENCY} or {aid.AMBULANCE} now." if now and a[0] != "poison" else "")
    return f"{head}\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) + f"\nImportant: {never}", {"topic": a[0], "urgent": now, "steps": list(steps)}


def _first(m: dict) -> bool:
    """Whether a sentence describes something first aid is for, and not a wish, a game or the past.

    Args:
        m (dict): The parts of the sentence.

    Returns:
        bool: True if so.
    """
    w = next((m[k] for k in ("w2", "w3", "w4", "w5") if m.get(k)), "").lower()
    if m.get("w4") and re.match(r"(?:i|we|he|she|they)(?:'d)? (?:want|need|would|will|should|can|could|like|love|hate)\b", w):
        return False
    if re.search(r"\b(?:movie|game|song|story|code|calorie|calories|fat|disk|cd|money|cash|time|appointment|remind|years? ago|last (?:year|month|week)|battery|laptop|phone|server|budget|allergy to)\b", w) or "?" in w[:-1]:
        return False
    a = aid.topic(w)
    if a is None:
        return False
    if not m.get("w4"):
        return True
    # "I have asthma" is a fact; "I burned my hand" and "he is choking" are happening.
    return not re.match(r"(?:i|my \w+) (?:have|has|had|am|'m) (?:a |an )?(?:asthma|epilepsy|allerg|chest|head|history|low|heart)", w) or bool(re.search(r"attack|shock|right now", w))


@SKILLS.add("apollo_symptoms", r"(?:i have|i've got|i'm having|i am having|i got|i've had|i feel|i'm feeling|i'm|i am|having|suffering from|got) (?:(?:a|an|some|very|really|bad|severe|terrible|slight|mild|strong|constant|so) )*(?P<w>.+)", r"(?:my |the |my (?P<who>\w+) (?:has|is) )(?P<w2>.+)", r"(?:check|assess|look at) (?:my|these|the) symptoms\s*:?\s*(?P<w3>.+)", r"should i (?:see|go to|call) (?:a|the) (?:doctor|hospital)(?: (?:for|about|with|because of) (?P<w4>.+))?", r"(?:what (?:helps|can i do) (?:against|for|about)|how (?:do i|to) get rid of|remed(?:y|ies) for) (?:a |an |my |the )?(?P<w5>.+)", r"(?P<w6>(?:help[,! ]+)?(?:i|my|he|she|someone|somebody|the baby|they)\b.+)",
            check=lambda m: "w4" in m or len(m) == 0 or _ill(m) or bool(m.get("w6")) and bool(aid.alarms(m["w6"])) and not re.search(r"\b(?:movie|film|book|story|novel|game|character|years? ago|last (?:year|month))\b", m["w6"], re.I))
def symptoms(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """How fast you need help with what you feel, what you can do yourself, and what would change that. Not a diagnosis.

    Say, for example: "I have a fever and a headache since yesterday".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` the symptoms.

    Returns:
        tuple[str, dict]: The level and the advice.

    Raises:
        ValueError: When no symptom is recognised.
    """
    w = next((m[k] for k in ("w3", "w", "w2", "w4", "w5", "w6") if m.get(k)), "")
    red, got = aid.alarms(text), aid.symptoms_in(w)
    if red:
        return f"Don't wait with this: {listed(red)}. Call {aid.EMERGENCY} or have someone take you to an emergency department now. Don't drive yourself, and don't eat or drink until a doctor has seen you." + (f" On the way: {listed([r['name'] for r in file_().all('record') if r.get('sort') == 'allergy'])} (allergies) belong in the first sentence you say there." if not is_guest() and any(r.get("sort") == "allergy" for r in file_().all("record")) else ""), {"level": "emergency", "why": red}
    if not got:
        raise ValueError(f"Tell me what you feel, since when, and how strong, for example \"I have a fever and a headache since yesterday\". If it feels like an emergency, call {aid.EMERGENCY}")
    long = re.search(r"\b(?:for|since) (?:the (?:last|past) )?(?:about )?(?P<n>\d+|a|two|three|four|several) (?P<u>day|week|month)s?", text, re.I)
    days = {"a": 1, "two": 2, "three": 3, "four": 4, "several": 4}.get(long["n"].lower(), 0) or int(long["n"]) if long and (long["n"].isdigit() or long["n"].lower() in ("a", "two", "three", "four", "several")) else 0
    days *= {"day": 1, "week": 7, "month": 30}[long["u"].lower()] if long else 1
    out, soon = [], False
    for title, _, doctor, do, note in got[:3]:
        out.append(f"{title}\n- Yourself: {do}.\n- See a doctor if {doctor}.\n- Good to know: {note}.")
        limit = {"Fever": 3, "Diarrhoea": 3, "Cough": 21, "Cold or sore throat": 10, "Back pain": 42, "Tiredness": 14, "Toothache": 1, "Vomiting or nausea": 1, "Joint pain": 14, "Constipation": 21, "Anxiety": 14, "Trouble sleeping": 90, "Burning when passing urine": 1}.get(title)
        soon = soon or bool(limit and days >= limit) or bool(re.search(r"\b(?:severe|terrible|unbearable|worse(?:ning)?|blood)\b", text, re.I))
    head = f"With what you describe{' (' + long[0].strip() + ')' if long else ''}, see a doctor today or tomorrow." if soon else "Nothing you say sounds like an emergency. This is general advice, not a diagnosis; I can't examine you."
    if not is_guest():
        ill = [r["name"] for r in file_().all("record") if r.get("sort") in ("condition", "diagnosis")]
        meds = [r["name"] for r in file_().all("medicine") if r.get("on", True)]
        if re.search(r"pregnan|cancer|chemo|transplant|immun|hiv|diabet|heart failure|kidney", " ".join(ill), re.I):
            out.append(f"Because of {listed(ill[:3])} in your medical file, ask a doctor sooner than others would.")
        if meds:
            out.append(f"You take {listed(meds[:4])}: ask a pharmacist before you add anything, or ask me \"can I take ibuprofen with {meds[0].lower()}\".")
    return f"{head}\n\n" + "\n\n".join(out) + f"\n\nCall {aid.EMERGENCY} for chest pain, trouble breathing, confusion, a stiff neck with fever, sudden weakness, or if you simply feel that something is very wrong.", {"level": "doctor soon" if soon else "yourself", "symptoms": [g[0] for g in got]}


def _ill(m: dict) -> bool:
    """Whether a sentence is about something felt in the body now.

    Args:
        m (dict): The parts.

    Returns:
        bool: True if so.
    """
    w = next((m[k] for k in ("w3", "w", "w2", "w5") if m.get(k)), "")
    if re.search(r"\b(?:\d+ ?(?:/|out of|of) ?10|of (?:the |this |my )?(?:job|work|project|you|waiting|it|this|him|her|code)|laptop|phone|car|app|feet to|cold (?:drink|water|coffee|room|start|email|call)|appointment|movie|song|panic attack|exam|interview|presentation|gas (?:bill|leak|cylinder|station|prices?)|back ?(?:up|end|pack|log|to|at|from|home|in))\b", w, re.I):
        return False
    if m.get("w2") and not m.get("who") and not re.search(r"hurt|ach|pain|burn|itch|swollen|swelling|sore|racing|pounding|bleed|dizz|numb|stiff|spinning|red\b", w, re.I):
        return False
    if re.fullmatch(r"(?:tired|exhausted|stressed out|cold|anxious)(?: (?:today|now|again))?", w, re.I) and not re.search(r"\bcold\b", w, re.I):
        return False                                              # small talk
    if m.get("w2") and re.fullmatch(r"[\w ]+? (?:hurts?|is hurting|aches?|pains?)(?: (?:a (?:bit|lot|little)|today|again|badly))*", w, re.I) and not aid.alarms(w):
        return False                                              # "my knee hurts" goes into the pain diary
    return bool(aid.symptoms_in(w) or aid.alarms(w))


@SKILLS.add("apollo_emergency_card", r"(?:make|show|create|open|give)(?: me)? (?:my |an? )?(?:emergency|medical|ice) (?:card|id|pass)", r"(?:add|save|set) (?:an? |my )?emergency contact\s*:?\s*(?P<n>[A-Za-z][\w .'-]*?)[ ,:]+(?P<p>\+?\d[\d \-]{7,16})", r"my emergency contact is (?P<n2>[A-Za-z][\w .'-]*?)[ ,:]+(?:at |on )?(?P<p2>\+?\d[\d \-]{7,16})", r"(?:delete|remove) (?:the )?emergency contact (?P<x>.+)")
def emergency_card(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """A card for your wallet or lock screen: blood group, allergies, conditions, medicines and whom to call.

    Say, for example: "make my emergency card".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``n`` and ``p`` a contact to add, ``x`` one to remove.

    Returns:
        tuple[str, dict]: Where the card is.

    Raises:
        ValueError: When there is nothing to put on it, or no such contact.
    """
    p = body.profile()
    people = list(p.get("contacts") or [])
    if m.get("n") or m.get("n2"):
        name, phone = (m.get("n") or m["n2"]).strip(), re.sub(r"[ \-]", "", m.get("p") or m["p2"])
        people = [c for c in people if c["name"].lower() != name.lower()] + [{"name": name, "phone": phone}]
        file_().put("profile", body.ME, contacts=people[:5])
        return f"{name} is on your emergency card. Say \"make my emergency card\" for the card itself.", {"contacts": len(people)}
    if m.get("x"):
        left = [c for c in people if m["x"].lower() not in c["name"].lower()]
        if len(left) == len(people):
            raise ValueError(f"There is no emergency contact called {m['x']}")
        file_().put("profile", body.ME, contacts=left)
        return "Removed.", {"contacts": len(left)}
    f = file_()
    rows = f.all("record")
    lines = [(t, listed([r["name"] for r in rows if r["sort"] in k])) for t, k in (("Allergies", ("allergy",)), ("Conditions", ("condition", "diagnosis")))]
    lines += [("Medicines", listed([f"{r['name']} {r['dose']}" for r in f.all("medicine") if r.get("on", True)])), ("Emergency contacts", listed([f"{c['name']} {c['phone']}" for c in people]))]
    if not p.get("blood") and not any(v for _, v in lines):
        raise ValueError("There is nothing to put on it yet. Say \"my blood group is O+\", \"add allergy: penicillin\" and \"my emergency contact is Priya 9800000000\"")
    from core.local_files import new
    path = new("apollo", "emergency_card.html")
    years = body.age(p)
    who = ", ".join(x for x in ({"m": "Male", "f": "Female"}.get(p.get("sex", ""), ""), f"{years} years" if years is not None else "", f"{p['height']:g} cm" if p.get("height") else "") if x)
    e = lambda t: html.escape(str(t))                             # noqa: E731
    cells = "".join(f"<dt>{e(t)}</dt><dd>{e(v or 'none known')}</dd>" for t, v in lines)
    path.write_text("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Emergency card</title><style>body{font:16px/1.45 system-ui,sans-serif;margin:24px;color:#111;background:#fff}main{max-width:440px;border:3px solid #b3261e;border-radius:12px;padding:18px}"
                    "h1{font-size:20px;margin:0;color:#b3261e}.b{font-size:44px;font-weight:700;margin:6px 0}dt{font-weight:600;margin-top:10px}dd{margin:0}@media print{body{margin:0}}</style>"
                    f"<main><h1>In an emergency</h1><div class=b>{e(p.get('blood') or 'Blood group unknown')}</div><div>{e(who)}</div><dl>{cells}</dl><p>Made on {date.today().isoformat()}. India: 112, ambulance 108.</p></main>", encoding="utf-8")
    say = [f"Blood group {p['blood']}" if p.get("blood") else "", *(f"{t.lower()}: {v}" for t, v in lines if v)]
    return f"Your emergency card is ready at {path}. It says: {'; '.join(x for x in say if x)}. Print it, or put a picture of it on your lock screen. Rescuers also look at the phone's own Medical ID: on Android in Settings, Safety and emergency; on iPhone in the Health app.", {"file": str(path), "contacts": plural(len(people), "contact")}
