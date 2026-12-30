"""
modules/apollo/aid.py

First aid and warning signs, as data. It needs no internet and no language model, because emergencies don't wait for either.

First aid follows the 2025 guidelines of the American Heart Association and the Red Cross; snake bites follow the Indian
national protocol. Numbers are Indian: 112 (all emergencies), 108 (ambulance), 1800 116 117 (poison centre, AIIMS), 14416
(Tele-MANAS, for the mind).
"""
from __future__ import annotations

import re
from typing import Optional

EMERGENCY, AMBULANCE, POISON, MIND = "112", "108", "1800 116 117", "14416"
CALL = f"Call {EMERGENCY} (or {AMBULANCE} for an ambulance) now, with the phone on speaker"

#: id | title | words | call at once | steps | never
AID: tuple[tuple[str, str, str, bool, tuple[str, ...], str], ...] = (
    ("cpr", "Not breathing: CPR", r"\bcpr\b|saans (?:nahi|nahin)|not breathing|no pulse|cardiac arrest|stopped breathing|collaps|unresponsive|resuscitat|heart (?:has )?stopped", True, (
        "Tap the shoulders and shout. No answer, and no normal breathing within 10 seconds (gasping isn't breathing): begin.", f"{CALL}. Send someone for a defibrillator (AED).",
        "Lay the person flat on the back on something firm. Kneel beside the chest.", "Heel of one hand in the middle of the chest, the other hand on top, arms straight.", "Push hard and fast: 5 to 6 cm deep, 100 to 120 times a minute. Let the chest rise fully each time.",
        "If you are trained: after every 30 pushes 2 breaths. If not, just keep pushing.", "Change with someone every 2 minutes. Use the AED as soon as it's there; it talks you through.", "Don't stop until the person breathes or help takes over.",
        "Children: one or two hands, about 5 cm. Babies: heel of one hand, about 4 cm; start with 2 to 5 gentle breaths if you can."), "Don't stop to look for a pulse or move the person around."),
    ("chokingbaby", "Baby choking", r"(?:\b(?:baby|babies|infant|newborn|(?:[1-9]|1[01]|\w+)[- ]months?[- ]old|bachch?[ae])\b.*(?:\bchok|can't breathe|\batak|\bphas))|\bchok\w*\b.*\b(?:baby|babies|infant|newborn|months?[- ]old)\b", True, (
        "Crying or coughing well: let the baby cough and watch closely.", f"No sound, no air, or turning blue: have someone call {EMERGENCY}. Lay the baby face down along your forearm, head lower than the body, and hold the head.",
        "Give 5 firm blows with the heel of your hand between the shoulder blades.", "Turn the baby face up. Give 5 quick pushes on the middle of the chest, just below the nipple line.",
        "Go on with 5 blows and 5 pushes until it comes out or the baby goes limp.", f"Limp: call {EMERGENCY}, lay the baby on something firm and begin baby CPR. Take out only what you can see."),
     "Never push on a baby's belly, never shake or hang the baby by the feet, and don't sweep blindly in the mouth. This is for babies under 1 year; older children get the adult steps with less force."),
    ("choking", "Choking", r"\bchok|ga?le (?:mein|me) (?:kuch )?(?:atak|phas|fas)", True, (
        "Ask: \"Are you choking?\" If the person coughs or speaks, let them cough and stay with them.", f"No sound, no air: have someone call {EMERGENCY}. Lean the person forward and give 5 firm blows with the heel of your hand between the shoulder blades.",
        "Then 5 abdominal thrusts: stand behind, fist just above the navel, the other hand over it, pull sharply in and up. In late pregnancy or if you can't reach around: push on the middle of the chest instead.",
        "Go on with 5 blows and 5 thrusts until it comes out.", "Babies under 1 year: face down along your forearm, head low, 5 blows on the back; then turn over and 5 pushes with the heel of one hand on the middle of the chest. Never thrust on a baby's belly.",
        "If the person goes limp: lay them down, call, and begin CPR. Take out only what you can see in the mouth.", "Alone? Blow yourself up against the back of a chair: thrust your upper belly onto its edge."), "Don't sweep blindly in the mouth, and don't give water."),
    ("heart", "Chest pain: treat it as a heart attack", r"heart attack|(?:seene|sine|chh?ati|chest) (?:mein|me|main) (?:\w+ )*?(?:dard|jalan|bhaari|dabav)|chest (?:pain|pressure|tight|hurt)|pain in (?:my |the )?chest|crushing pain", True, (
        f"{CALL}. Don't drive yourself.", "Sit the person down, half upright, knees bent. Loosen tight clothes.", "Ask about allergies. If the person isn't allergic to aspirin, has no bleeding and the emergency service agrees: chew one ordinary aspirin (300 to 325 mg).",
        "Nitroglycerin only if it was prescribed to this person.", "Stay beside them. If they stop breathing normally, begin CPR."), "Don't wait to see whether it passes. Women, older people and diabetics may have only breathlessness, nausea or back and jaw pain."),
    ("stroke", "Stroke", r"\bstroke\b|face (?:is )?droop|slurred|one side (?:is )?(?:weak|numb)|can't (?:speak|move (?:one|his|her|my) (?:arm|side))", True, (
        "BE FAST: Balance gone, Eyes that see badly, Face that hangs on one side, Arm that sinks, Speech that is slurred; Time to call.", f"{CALL}. Say \"stroke\" and when it began; some treatments work only in the first hours.", "Lay the person down with the head slightly raised; on the side if they vomit or are drowsy.", "Note the time they were last well, and their medicines."), "Nothing to eat or drink, and no aspirin: a stroke can be a bleeding."),
    ("bleeding", "Heavy bleeding", r"bleed(?:ing)?(?! gums)|khoon (?:bah|beh|ruk nahi|band nahi)|deep cut|blood (?:is )?(?:spurting|won't stop)|severed|amputat", True, (
        "Press hard on the wound with a clean cloth, with both hands if you must, without lifting it to look.", f"If it soaks through or spurts: call {EMERGENCY}. Put more cloth on top and press harder.", "Lay the person down and keep them warm.", "An arm or leg that goes on bleeding: a wide band 5 to 7 cm above the wound (not on a joint), twist it tight with a stick until the bleeding stops, and write down the time.", "Keep pressing for at least 10 minutes, then bandage firmly.", "A severed finger: in a clean bag, that bag on ice, never directly on ice."), "Don't pull out something that is stuck in the wound; press around it."),
    ("nosebleed", "Nosebleed", r"nose ?bleed|(?:my )?nose is bleeding|bleeding (?:from the )?nose", False, ("Sit upright and lean forward.", "Pinch the soft part of the nose shut for 10 to 15 minutes without letting go. Breathe through the mouth and spit out blood.", "Something cold on the bridge of the nose may help.", "See a doctor if it goes on for 30 minutes, after a blow to the head, or if you take blood thinners."), "Don't lean back and don't stuff the nose deeply."),
    ("burn", "Burns and scalds", r"\bburn(?:t|ed|s)?\b|scald|hot (?:oil|water) (?:fell|spilled|splash)", False, (
        "Cool it at once under cool running water for 20 minutes. It helps up to 3 hours after the burn.", "Take off rings, watches and clothes near it, but not what sticks to the skin.", "Cover it loosely with cling film or a clean, lint-free cloth.", "To a hospital: larger than the person's palm, on face, hands, feet, joints or genitals, white, brown or charred skin, any burn from electricity or chemicals, breathed-in smoke, small children.", "A pain killer from the pharmacy helps."), "No ice, no toothpaste, turmeric, butter or oil, and don't open blisters."),
    ("electric", "Electric shock", r"bijli ka jhatka|electric(?:al)? shock|electrocut|got (?:a )?shock|touched (?:a )?live wire", True, ("Don't touch the person while they touch the current. Switch off the mains or pull the plug.", "If you can't, push the source away with something dry that doesn't conduct (wood, plastic), standing on dry ground. From high-voltage lines stay at least 20 metres away.", f"{CALL}.", "Not breathing normally: begin CPR.", "See a doctor after every shock from the mains, even when all seems well: the heart can react hours later."), "Never go near a fallen power line."),
    ("snake", "Snake bite", r"snake ?(?:bite|bit)?|bitten by a snake|saa?np ne", True, ("Get away from the snake. Remember how it looked, but don't hunt it.", f"{CALL}, and go straight to a hospital that has antivenom. That is the only cure.", "Keep the person calm and lying still; walking spreads the venom.", "Keep the bitten limb still with a splint, as for a broken bone, level with the heart.", "Take off rings, watch, shoes and tight clothes.", "Note the time of the bite, and lay the person on their side if they vomit."), "Don't cut, suck, tie off, wash with chemicals, ice or shock it, and don't lose time with healers."),
    ("bite", "Dog, cat or monkey bite", r"(?:dog|cat|monkey|bat|animal|rabid) ?(?:bite|bit|scratch)|bitten by (?:a )?(?:dog|cat|monkey)", False, ("Wash the wound at once with soap and running water for 15 minutes. This alone prevents many cases of rabies.", "Put on povidone-iodine or alcohol.", "Go to a doctor or a government hospital today for the rabies vaccine, and for deep bites immunoglobulin into the wound. Tetanus too.", "Take all doses, on the days they give you."), "Rabies is deadly once symptoms begin, so don't wait to see how the animal does. No chilli, turmeric or oil on the wound."),
    ("sting", "Bee, wasp or scorpion sting", r"\b(?:bee|wasp|hornet|scorpion|insect)s?\b.*(?:sting|stung|bite|bit)|stung", False, ("Scrape a bee's sting out sideways at once.", "Wash it, then something cold for 10 minutes, again and again.", f"Call {EMERGENCY} if the face or throat swells, with trouble breathing, dizziness, or hives all over (see: allergic shock).", "Scorpion: go to a hospital, above all with children, or with sweating, vomiting or a racing heart."), "Don't squeeze the sting."),
    ("allergy", "Allergic shock", r"anaphyla|allergic (?:shock|reaction)|throat (?:is )?(?:swelling|closing)|(?:face|lips|tongue) (?:is |are )?swelling|swollen (?:tongue|throat|lips)", True, (f"{CALL}.", "Adrenaline pen, if there is one: into the outer thigh, through clothes if needed, hold it for 3 seconds. That is the treatment; tablets are too slow.", "Lay the person down with legs raised. If breathing is hard, let them sit; if drowsy, on the side.", "No better after 5 minutes: a second pen into the other thigh.", "To a hospital even when it gets better; it can come back within hours."), "Don't let the person stand up or walk."),
    ("asthma", "Asthma attack", r"asthma (?:attack)?|wheez", False, ("Sit upright, lean slightly forward, stay calm.", "The blue reliever inhaler (salbutamol): 1 puff every 30 to 60 seconds, up to 10, best through a spacer, breathing slowly and deeply.", f"Call {EMERGENCY} if it doesn't help within 10 minutes, if the person can't finish a sentence, or lips turn blue.", "While you wait, 10 more puffs after 10 minutes."), "Don't let the person lie down."),
    ("seizure", "Seizure", r"seizure|epilep|convuls|\b(?:having|has|had|have) (?:a )?fits?\b(?! me)", False, ("Note the time. Clear hard things away and put something soft under the head.", "Let it run; it nearly always stops by itself within 3 minutes.", "Afterwards roll the person on their side and stay until they are fully awake.", f"Call {EMERGENCY} if it lasts over 5 minutes, comes again, is the first one, happens in water, in pregnancy or with diabetes, or the person is hurt or doesn't wake."), "Don't hold the person down, and put nothing in the mouth: no spoon, water, onion or shoe."),
    ("faint", "Fainting", r"\bfaint|behosh|passed out|blacked out|lost consciousness", False, ("Lay the person flat and raise the legs.", "Fresh air, loosen the collar.", "They should come round within a minute. Then sit up slowly and drink something.", f"Not awake after a minute, chest pain, a fall on the head, pregnancy, or during sport: call {EMERGENCY}. Not breathing normally: CPR."), "Don't give anything to drink to someone who isn't fully awake."),
    ("heat", "Heatstroke", r"heat ?stroke|heat exhaustion|sun ?stroke|\bloo\b lag|overheated in the sun", True, ("Confused, stumbling, unconscious, or hotter than 40 °C: that is heatstroke and an emergency.", f"{CALL}.", "Cool first, transport second: into a tub of cold water up to the neck if you can. Otherwise soak clothes and skin with water and fan hard, ice at neck, armpits and groin.", "If fully awake: small sips of water or ORS.", "Tired, sweating, cramps but clear in the head (heat exhaustion): shade, lie down, legs up, ORS. If it isn't better in 30 minutes, treat it as heatstroke."), "Fever medicine doesn't help here and can harm."),
    ("lowsugar", "Low blood sugar", r"hypo(?:glyc)?|low (?:blood )?sugar", False, ("Awake and able to swallow: 15 g of fast sugar: 3 teaspoons of sugar in water, half a glass of juice or 3 to 4 glucose tablets. Not chocolate, it's too slow.", "Measure after 15 minutes. Still under 70: again.", "Then eat something with starch.", f"Drowsy or unconscious: nothing by mouth. Lay them on the side, glucagon if there is some, call {EMERGENCY}."), "Don't give insulin."),
    ("poison", "Poisoning or overdose", r"poison|overdos|swallowed|zeher|drank (?:phenyl|acid|bleach|kerosene|pesticide)|too many (?:pills|tablets)|pesticide|insecticide|gas leak|carbon monoxide", True, (f"Call the poison centre, {POISON} (day and night, free), or {EMERGENCY} if the person is drowsy, has fits or trouble breathing.", "Have the packet ready: what, how much, when, and the person's weight.", "On the skin: clothes off, rinse for 20 minutes. In the eyes: rinse for 20 minutes. Gas: out into fresh air, if you can do it safely.", "Drowsy but breathing: on the side. Not breathing: CPR; with poison on the lips only push, no breaths.", f"If it was on purpose, tell the doctors so; they won't judge. Afterwards {MIND} listens, free, day and night."), "Don't make them vomit, and give no milk, salt water or charcoal unless the poison centre says so."),
    ("fracture", "Broken bone or sprain", r"fractur|broken (?:bone|arm|leg|wrist|finger|ankle|rib)|broke my|sprain|twisted (?:my )?(?:ankle|knee)|dislocat", False, ("Keep it still the way you found it. Splint it with something firm above and below, padded.", "Cold for 15 minutes with a cloth between, every 2 hours.", "Raise it if that doesn't hurt.", "Check that fingers or toes beyond it are warm and pink and can feel.", f"Call {EMERGENCY}: bone through the skin, a limb at an odd angle, cold or numb below, or hips, back or neck.", "Sprain: hospital if you can't take four steps. Otherwise move it gently after a day or two."), "Don't straighten it, and don't move someone who may have hurt the neck or back unless they're in danger."),
    ("head", "Head injury", r"head injury|(?:hit|bumped|banged|injured) (?:my|his|her|their|the) head|concuss", False, (f"Call {EMERGENCY}: unconscious even briefly, vomiting more than once, a fit, worse headache, confusion, one pupil larger, clear fluid from nose or ear, weakness, on blood thinners.", "Otherwise sit down, cold on the bump, and someone stays with you for 24 hours.", "Sleeping is allowed if the person was normal before; wake them once or twice in the first night.", "No sport, driving or alcohol until every sign is gone."), "Don't move the neck if it hurts."),
    ("eye", "Something in the eye", r"\beyes?\b.*(?:chemical|acid|splash|something|dust|metal|burn)|(?:chemical|acid|dust|something) in (?:my|the|his|her) eye", False, ("Chemical: hold the eye open under running lukewarm water for at least 20 minutes, at once, then to a hospital.", "Dust: blink, rinse with clean water or saline. Take out contact lenses.", "Metal or glass stuck in the eye: cover both eyes loosely and go to a hospital."), "Don't rub, and don't pull out what is stuck."),
    ("drowning", "Drowning", r"drown", True, ("Don't go in unless you are trained: reach a stick, throw something that floats.", f"{CALL}.", "Out of the water and not breathing normally: first 2 breaths (here breaths matter most), then CPR, 30 pushes and 2 breaths.", "Breathing: on the side, wet clothes off, keep warm.", "To a hospital in any case; the lungs can fail hours later."), "Don't press water out of the belly."),
    ("shockdehyd", "Diarrhoea and dehydration", r"dehydrat|\bors\b|oral rehydration", False, ("ORS from the packet, in exactly the water it says. Small sips, a cup after each loose stool.", "No packet: 1 litre of clean water, 6 level teaspoons of sugar, half a level teaspoon of salt. Measure exactly.", "Go on eating: rice, banana, curd, khichdi. Babies go on with breast milk.", "To a doctor: blood in the stool, high fever, no urine for 8 hours, sunken eyes, drowsiness, a small child, or longer than 3 days."), "No medicine that stops diarrhoea when there is blood or fever, and none for children."),
)


def topic(words: str) -> Optional[tuple]:
    """The first-aid entry some words are about.

    Args:
        words (str): Such as "my dad has chest pain".

    Returns:
        Optional[tuple]: The row of ``AID``, or None.
    """
    low = words.lower()
    order = sorted(AID, key=lambda a: a[0] not in ("nosebleed", "sting", "bite", "snake", "eye", "lowsugar", "asthma", "heat", "chokingbaby"))   # the narrower ones first
    return next((a for a in order if re.search(a[2], low)), None)


#: Combinations that can't wait: words that must all be there | what it can be.
RED: tuple[tuple[tuple[str, ...], str], ...] = (
    ((r"chest (?:pain|pressure|tight|hurt|feels (?:tight|heavy))|pain in (?:my |the )?chest",), "chest pain can be the heart"),
    ((r"(?:can't|cannot|can not|can barely|hard to|trouble|difficulty|struggling to|short(?:ness)? of) breath|breathless|gasping",), "trouble breathing"),
    ((r"worst headache|thunderclap|sudden(?:ly)? (?:severe|terrible|bad) headache|severe sudden headache",), "a sudden, worst-ever headache can be a bleeding"),
    ((r"fever|temperature", r"stiff neck|neck (?:is )?stiff"), "fever with a stiff neck can be meningitis"),
    ((r"fever", r"confus|drows|hard to wake|disorient"), "fever with confusion"),
    ((r"fever", r"purple|spots that don't fade|bleeding (?:gums|spots)|rash that doesn't fade"), "fever with bleeding or purple spots (meningitis, severe dengue)"),
    ((r"droop|slurred|one side (?:of (?:my|his|her|the) (?:face|body) )?(?:is |feels |went )?(?:weak|numb|paraly|droop)|sudden(?:ly)? (?:weak|numb|blind)|can't speak",), "signs of a stroke"),
    ((r"vomit\w* blood|coughing up blood|blood in (?:my )?vomit|black (?:stool|poop|tarry)",), "bleeding inside"),
    ((r"faint|passed out|collaps", r"chest|heart|exercise|running|palpitation"), "fainting with heart signs"),
    ((r"(?:testic|scrot)\w*", r"pain|swell"), "sudden pain in a testicle must be operated on within hours"),
    ((r"pregnan", r"bleed|severe (?:pain|headache)|vision|swollen (?:face|hands)|baby (?:isn't|not) moving"), "warning signs in pregnancy"),
    ((r"(?:tongue|throat|lips|face) (?:is |are )?swell|swollen (?:tongue|throat|lips)",), "swelling that can close the throat"),
    ((r"(?:lost|losing|no) (?:control of (?:my )?(?:bladder|bowel)|feeling (?:in|between) (?:my )?(?:legs|groin))|numb (?:groin|saddle)", r"back|leg|bladder|bowel|numb"), "back trouble that presses on the nerves"),
)

#: id | title | words | when a doctor soon | what you can do | what to ask yourself
SYMPTOMS: tuple[tuple[str, str, str, str, str], ...] = (
    ("Fever", r"\bfever|feverish|chills", "over 3 days, above 39.5 °C, with a rash, severe pain, bleeding, vomiting, or after a stay where there is malaria or dengue. In the monsoon ask early for a dengue and malaria test", "rest, 2 to 3 litres to drink, light clothes, lukewarm cloths. Paracetamol as the packet says helps you feel better", "until dengue is ruled out, no ibuprofen, aspirin or diclofenac: they make bleeding worse"),
    ("Headache", r"head ?ache|migraine|head (?:is )?(?:hurts?|hurting|pounding)", "it is new and strong, gets worse over days, wakes you at night, comes with fever, or after a blow to the head", "drink water, a dark quiet room, a short walk, look at screens less, regular meals and sleep", "pain killers on more than 10 to 15 days a month cause headaches themselves"),
    ("Cough", r"\bcough", "longer than 3 weeks (in India also think of tuberculosis), with blood, night sweats, weight loss, fever over 3 days or breathlessness", "honey in warm water (not for babies under 1), steam-free moist air, plenty to drink, no smoke", "a cough after a cold often lasts 3 weeks without any danger; antibiotics don't shorten it"),
    ("Cold or sore throat", r"\bcold\b|runny nose|blocked nose|stuffy|sneez|sore throat|throat (?:hurts|pain|is sore)", "you can't swallow fluids, one side of the throat swells, fever over 3 days, or it isn't better after 10 days", "salt-water gargle, saline for the nose, warm drinks, rest", "colds are viruses, so antibiotics do nothing for them"),
    ("Stomach pain", r"(?:stomach|belly|tummy|abdominal|abdomen)[ -]?(?:ache|pain|cramps?|hurts?)|pain in (?:my )?(?:stomach|belly|abdomen)|cramps", "it moves to the lower right, gets steadily worse, the belly is hard, with fever, blood, or vomiting that won't stop, in pregnancy", "small sips, light food such as khichdi or curd rice, warmth on the belly", "strong pain for over 6 hours belongs to a doctor the same day; don't cover it with pain killers"),
    ("Diarrhoea", r"diarrh|loose (?:motions?|stools?)|upset stomach|food poisoning", "there is blood, high fever, no urine for 8 hours, or it lasts over 3 days; children and older people sooner", "ORS after every loose stool, go on eating, wash hands", "what threatens you is the lost water, so drink before you feel thirsty"),
    ("Vomiting or nausea", r"vomit|nause|throwing up|puking", "you keep nothing down for a day, there is blood, strong belly pain, or a headache with it", "small sips of ORS every few minutes, then dry toast or banana", "if you take tablets every day and can't keep them down, ask your doctor what to do"),
    ("Acidity", r"acidity|heartburn|acid reflux|indigestion|gas(?:tric| trouble)?\b|bloat", "it comes more than twice a week, swallowing is hard, you lose weight, or stools are black", "smaller and earlier meals, less chilli, fat, coffee, alcohol and tobacco, head of the bed higher", "burning behind the breastbone with sweating, breathlessness or pain in the arm or jaw can be the heart: call 112"),
    ("Back pain", r"\bback ?(?:ache|pain|hurts?)|pain in (?:my )?(?:lower )?back", "it follows a fall, comes with fever or weight loss, runs down the leg with weakness, or lasts over 6 weeks", "keep moving, warmth, short walks, change position often", "bed rest makes it last longer. Numbness between the legs or trouble with the bladder is an emergency"),
    ("Dizziness", r"dizz|light ?headed|vertigo|room (?:is )?spinning", "it comes with a new headache, double vision, palpitations or hearing loss, or keeps coming back", "sit or lie down, drink, get up slowly, eat something", "new medicines, too little to drink and low blood pressure are common causes; measure your blood pressure"),
    ("Tiredness", r"tired(?:ness)?|fatigue|exhausted|no energy|weakness|weak all", "it lasts over 2 to 3 weeks although you sleep, or with weight loss, fever, breathlessness or low mood", "regular sleep, daylight in the morning, movement, enough to drink", "a blood count, ferritin, B12, vitamin D, TSH and sugar find the common causes; in India low iron, B12 and vitamin D are frequent"),
    ("Rash or itching", r"\brash|itch|hives|spots on my skin", "it spreads fast, blisters, hurts, comes with fever, or after a new medicine", "cool cloths, plain moisturiser, short nails, no new soaps", "hives with swelling of the face or trouble breathing: call 112"),
    ("Joint pain", r"joint pain|(?:knee|ankle|wrist|shoulder|elbow|hip)s? (?:hurts?|pain|ache|swollen)|swollen joint", "the joint is hot, red and swollen, you have a fever, you can't put weight on it, or it lasts over 2 weeks", "relative rest, cold for a fresh injury, gentle movement afterwards", "say \"log knee pain 4 of 10\" and I'll show how it goes"),
    ("Burning when passing urine", r"burn\w* (?:when|while|on) (?:i )?(?:pee|urinat|passing)|uti\b|urine infection|painful urinat|burning urine", "it lasts over a day or two; at once with fever, back pain, blood, in pregnancy, or for men", "drink more, don't hold it", "antibiotics only after a doctor has looked, best with a urine test"),
    ("Palpitations", r"palpitat|heart (?:is )?(?:racing|pounding|skipping|fluttering)|racing heart", "it comes often, lasts for minutes, or heart illness or sudden death runs in the family", "sit down, slow breaths, drink water, less coffee and energy drinks; count your pulse", "with chest pain, breathlessness or fainting: call 112"),
    ("Constipation", r"constipat|can't poop|hard stools?", "it is new after 45, there is blood, weight loss or strong pain, or it lasts over 3 weeks", "fibre 25 to 30 g a day, water, a walk, time after breakfast; isabgol with plenty of water", "iron tablets, some pain killers and blood pressure tablets cause it"),
    ("Toothache", r"tooth ?ache|tooth (?:hurts|pain)|gum (?:pain|swelling)|swollen gum", "always within days; at once when the face swells or with fever", "rinse with warm salt water, sleep with the head raised, a cold pack outside", "a painful tooth doesn't heal by itself, even when the pain stops"),
    ("Red or sore eye", r"(?:red|sore|itchy|dry|watery) eyes?|pink ?eye|conjunctivit|eye (?:pain|infection)", "it hurts, you see worse, light hurts, you wear contact lenses, or pus comes", "wash hands, own towel, no lenses, artificial tears", "steroid drops without a doctor can damage the eye"),
    ("Trouble sleeping", r"insomnia|can't sleep|trouble sleeping|sleepless", "it lasts over 3 months, you snore and wake up tired, or your mood sinks", "the same time to get up, daylight, no coffee after noon, screens away an hour before bed", "say \"when should I go to bed\" and I'll work it out"),
    ("Anxiety", r"anxi(?:ous|ety)|panic|overwhelmed|stressed out|very stressed", "it keeps you from work, sleep or people for over 2 weeks", "breathe out longer than in for five minutes, move, talk to someone", "say \"guide my breathing\". Tele-MANAS listens free, day and night: 14416"),
)


def symptoms_in(words: str) -> list[tuple]:
    """The symptoms some words name.

    Args:
        words (str): A sentence.

    Returns:
        list[tuple]: Rows of ``SYMPTOMS``.
    """
    return [s for s in SYMPTOMS if re.search(s[1], words, re.I)]


def alarms(words: str) -> list[str]:
    """Reasons in a sentence to get help at once.

    Args:
        words (str): The sentence.

    Returns:
        list[str]: Such as "fever with a stiff neck can be meningitis".
    """
    t = re.sub(r"\b(?:no|not|without|don't have(?: any)?)\s+(?:any )?[\w ]{3,30}?(?=,|\.|;|$| but| and)", " ", words.lower())
    return [why for need, why in RED if all(re.search(n, t) for n in need)]
