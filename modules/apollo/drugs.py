"""
modules/apollo/drugs.py

What Hestia knows about medicines: Indian brand names, which substances belong together, and the combinations that hurt people
most often. It is short on purpose. That something isn't in it never means that it is safe.

The combinations are those that national formularies (BNF, NFI) and labels mark as serious, in plain words.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

_BRANDS = """
paracetamol: crocin, dolo, dolo 650, calpol, pacimol, metacin, p 650, tylenol, panadol, acetaminophen, fepanil
ibuprofen: brufen, advil, ibugesic, nurofen
ibuprofen+paracetamol: combiflam, flexon, ibugesic plus
aspirin: disprin, ecosprin, loprin, aspro
diclofenac: voveran, voltaren, reactin, dynapar qps
diclofenac+paracetamol: dynapar, voveran plus
aceclofenac: zerodol, hifenac
aceclofenac+paracetamol: zerodol p, zerodol sp, hifenac p, signoflam, acemiz plus
mefenamic acid: ponstan, meftal
mefenamic acid+dicyclomine: meftal spas, cyclopam mf
paracetamol+dicyclomine: cyclopam
naproxen: naprosyn, xenar, naxdom 250
naproxen+domperidone: naxdom
etoricoxib: nucoxia, arcoxia, etoshine
nimesulide: nise, nimulid
nimesulide+paracetamol: sumo, nicip plus
ketorolac: ketorol, toradol, ketanov
paracetamol+propyphenazone+caffeine: saridon
paracetamol+phenylephrine+chlorpheniramine: sinarest, d cold total, d cold, coldact, cheston cold, wikoryl, febrex plus, nicip cold
paracetamol+phenylephrine+caffeine: vicks action 500
tramadol: contramal, tramazac
tramadol+paracetamol: ultracet
codeine+chlorpheniramine: corex, phensedyl
dextromethorphan+chlorpheniramine: tusq dx, alex, benadryl dr
diphenhydramine: benadryl
pantoprazole: pan, pan 40, pantocid, pantop
pantoprazole+domperidone: pan d, pantocid d
omeprazole: omez, ocid
rabeprazole: razo, rablet
rabeprazole+domperidone: razo d, rablet d
esomeprazole: nexpro
esomeprazole+domperidone: nexpro rd
ranitidine: rantac, zinetac, aciloc
famotidine: famocid
magnesium hydroxide+aluminium hydroxide: gelusil, digene, mucaine
ondansetron: emeset, ondem, vomikind
domperidone: domstal
loperamide: imodium, eldoper, lopamide
azithromycin: azithral, azee, zithromax
clarithromycin: claribid
amoxicillin: mox, novamox
amoxicillin+clavulanic acid: augmentin, clavam, moxikind cv, moxclav
cefixime: taxim o, zifi
ciprofloxacin: ciplox, cifran
levofloxacin: levoflox, loxof
ofloxacin: zanocin, oflox
ofloxacin+ornidazole: o2, zenflox oz
norfloxacin+tinidazole: norflox tz
doxycycline: doxy, doxt sl
metronidazole: flagyl, metrogyl
linezolid: linospan, lizolid
fluconazole: forcan, zocon, flucos
cetirizine: cetzine, okacet, alerid, zyrtec
levocetirizine: levocet, xyzal, teczine, 1 al
levocetirizine+montelukast: montair lc, montek lc
fexofenadine: allegra
loratadine: lorfast, claritin
chlorpheniramine: piriton, cadistin
pheniramine: avil
montelukast: montair, singulair
salbutamol: asthalin, ventolin, albuterol
budesonide+formoterol: foracort, budamate, symbicort
theophylline: deriphyllin, unicontin
prednisolone: wysolone, omnacortil
dexamethasone: decadron, dexona
metformin: glycomet, glyciphage, okamet, cetapin
metformin+glimepiride: glycomet gp, amaryl m, gluconorm g, gemer
glimepiride: amaryl, glimy
gliclazide: diamicron, glizid
sitagliptin: januvia, istavel
sitagliptin+metformin: janumet, istamet
vildagliptin: galvus, zomelis
dapagliflozin: forxiga, dapanorm
empagliflozin: jardiance
insulin: lantus, novorapid, mixtard, humalog, actrapid, tresiba, huminsulin
semaglutide: ozempic, rybelsus, wegovy
levothyroxine: thyronorm, eltroxin, thyrox, thyroxine
telmisartan: telma, telsar, telmikind
telmisartan+amlodipine: telma am
telmisartan+hydrochlorothiazide: telma h
losartan: losar, repace, losacar
olmesartan: olmezest, olmy
ramipril: cardace, ramistar
enalapril: envas
amlodipine: amlong, amlokind, stamlo, amlopres
cilnidipine: cilacar
nifedipine: calcigard
atenolol: aten, tenormin
metoprolol: metolar, met xl, betaloc
propranolol: ciplar, inderal
furosemide: lasix
spironolactone: aldactone
atorvastatin: atorva, storvas, lipitor, tonact
rosuvastatin: rosuvas, crestor, rozavel
simvastatin: simvotin, zocor
clopidogrel: clopilet, plavix, deplatt
clopidogrel+aspirin: clopilet a, deplatt a
warfarin: warf, coumadin, uniwarfin
acenocoumarol: acitrom, nicoumalone
rivaroxaban: xarelto, rivaflo
apixaban: eliquis, apigat
dabigatran: pradaxa
digoxin: lanoxin
amiodarone: cordarone, tachyra
nitroglycerin: sorbitrate, glyceryl trinitrate, isosorbide, nitrocontin, angised
sildenafil: viagra, manforce, penegra, suhagra
tadalafil: cialis, megalis, tadacip
escitalopram: nexito, cipralex, s citadep, rexipra
sertraline: serta, zoloft, daxid
fluoxetine: fludac, prozac
paroxetine: pexep, paxidep
venlafaxine: venlor, veniz xr
duloxetine: duzela, duvanta
amitriptyline: tryptomer
clonazepam: rivotril, lonazep, clonotril, petril
alprazolam: alprax, restyl, xanax
diazepam: valium, calmpose
lorazepam: ativan
zolpidem: zolfresh, ambien
lithium: licab, lithosun
quetiapine: qutipin, seroquel
valproate: valparin, encorate, epilex
carbamazepine: tegretol, tegrital
phenytoin: eptoin, dilantin
levetiracetam: levipil, keppra
gabapentin: gabapin, neurontin
pregabalin: lyrica, pregalin
methotrexate: folitrax, trexall
allopurinol: zyloric
colchicine: zycolchin
hydroxychloroquine: hcqs, plaquenil
iron: livogen, orofer, autrin, dexorange, ferrous sulphate, ferrous ascorbate
calcium: shelcal, ccm, calcimax, gemcal
isotretinoin: accutane, isotroin, tretiva, sotret
ethinylestradiol+levonorgestrel: ovral l, loette, birth control pill, the pill, contraceptive pill
levonorgestrel: i pill, unwanted 72
finasteride: finpecia, propecia
minoxidil: mintop, tugain
st john's wort: hypericum
alcohol: beer, wine, whisky, rum, vodka, drinks
caffeine: coffee, energy drink, red bull
creatine: creatine monohydrate
"""
#: kind | substances
_KINDS = """
nsaid: ibuprofen, diclofenac, aceclofenac, naproxen, mefenamic acid, etoricoxib, nimesulide, ketorolac, piroxicam, indomethacin
aspirin: aspirin
thinner: warfarin, acenocoumarol, rivaroxaban, apixaban, dabigatran
vka: warfarin, acenocoumarol
antiplatelet: clopidogrel, aspirin, prasugrel, ticagrelor
ssri: escitalopram, citalopram, sertraline, fluoxetine, paroxetine, venlafaxine, duloxetine, fluvoxamine
serotonin: tramadol, linezolid, st john's wort, dextromethorphan, sumatriptan, amitriptyline
maoi: linezolid, phenelzine, selegiline, moclobemide
opioid: tramadol, codeine, morphine, oxycodone, tapentadol, fentanyl
sedative: clonazepam, alprazolam, diazepam, lorazepam, zolpidem, pregabalin, gabapentin, quetiapine, chlorpheniramine, diphenhydramine, pheniramine, amitriptyline
nitrate: nitroglycerin
pde5: sildenafil, tadalafil, vardenafil
raas: telmisartan, losartan, olmesartan, valsartan, ramipril, enalapril, lisinopril, perindopril
potassium: spironolactone, eplerenone, potassium
diuretic: hydrochlorothiazide, furosemide, chlorthalidone, indapamide, torsemide
statin: atorvastatin, simvastatin, lovastatin, rosuvastatin
statin3a4: atorvastatin, simvastatin, lovastatin
macrolide: clarithromycin, erythromycin
azole: fluconazole, itraconazole, ketoconazole, voriconazole
qt: azithromycin, clarithromycin, levofloxacin, ciprofloxacin, moxifloxacin, ondansetron, domperidone, hydroxychloroquine, amiodarone, escitalopram, citalopram, haloperidol, quetiapine
quinolone: ciprofloxacin, levofloxacin, ofloxacin, norfloxacin, moxifloxacin
minerals: iron, calcium, magnesium hydroxide, aluminium hydroxide, zinc
tetracycline: doxycycline, minocycline, tetracycline
nitroimidazole: metronidazole, tinidazole, ornidazole
sugarlow: insulin, glimepiride, gliclazide, glibenclamide, glipizide
betablocker: atenolol, metoprolol, propranolol, bisoprolol, carvedilol, nebivolol
slowca: verapamil, diltiazem
steroid: prednisolone, dexamethasone, methylprednisolone, deflazacort
decongestant: phenylephrine, pseudoephedrine
antiepileptic: carbamazepine, phenytoin, rifampicin, st john's wort
pill: ethinylestradiol, levonorgestrel
penicillin: amoxicillin, ampicillin, penicillin, clavulanic acid
"""
#: kind or substance | kind or substance | how bad (3 don't, 2 only with a doctor, 1 mind the time or watch) | why
_PAIRS = """
nsaid|thinner|3|both together cause dangerous bleeding, above all in the stomach. Paracetamol is the usual pain killer beside a blood thinner
aspirin|thinner|3|both together cause dangerous bleeding, unless your heart doctor wants exactly that
nsaid|antiplatelet|2|the stomach bleeds more easily, and ibuprofen can block the protection of aspirin for the heart
nsaid|nsaid|3|two of one kind don't help more, but harm stomach and kidneys twice
nsaid|raas|2|the pressure rises and the kidneys can fail, sooner still with a water tablet or too little to drink
nsaid|diuretic|2|the water tablet works less and the kidneys suffer
nsaid|steroid|2|ulcers and stomach bleeding become much more likely
nsaid|ssri|2|bleeding in the stomach becomes more likely
nsaid|lithium|3|lithium rises to poisonous levels
nsaid|methotrexate|3|methotrexate can rise to poisonous levels
nsaid|alcohol|2|the stomach bleeds more easily
raas|potassium|2|potassium can rise dangerously; it has to be measured
raas|lithium|2|lithium can rise to poisonous levels
diuretic|lithium|3|lithium rises to poisonous levels
vka|macrolide|2|the blood thins too much; the INR has to be checked within days
vka|azole|3|the blood thins far too much
vka|nitroimidazole|3|the blood thins far too much
vka|quinolone|2|the blood can thin too much; have the INR checked
vka|paracetamol|1|a few tablets are fine; every day for over a week raises the INR, so have it checked
vka|antiepileptic|2|the thinner works less or unevenly
vka|alcohol|2|the effect swings, and bleeding becomes more likely
ssri|serotonin|2|too much serotonin: shaking, sweating, fever, confusion
ssri|maoi|3|life-threatening serotonin syndrome
ssri|thinner|2|bleeding becomes more likely
opioid|sedative|3|together they can stop your breathing in sleep
opioid|alcohol|3|together they can stop your breathing
sedative|alcohol|3|together they can stop your breathing, and accidents become likely
sedative|sedative|2|the drowsiness adds up; don't drive
nitrate|pde5|3|the blood pressure can collapse, which is deadly
macrolide|statin3a4|3|muscles can break down; the statin is usually paused
azole|statin3a4|2|muscles can break down
slowca|betablocker|3|the heart can become far too slow
slowca|simvastatin|2|muscles can break down
qt|qt|2|the heart rhythm can go wrong, above all with low potassium or heart illness
digoxin|macrolide|2|digoxin can become poisonous
digoxin|amiodarone|2|digoxin can become poisonous
digoxin|diuretic|2|low potassium makes digoxin dangerous
theophylline|quinolone|2|theophylline can become poisonous
theophylline|macrolide|2|theophylline can become poisonous
allopurinol|azathioprine|3|the marrow can fail
quinolone|minerals|1|iron, calcium and antacids hold the antibiotic back; take it 2 hours before or 6 hours after them
tetracycline|minerals|1|iron, calcium and antacids hold the antibiotic back; leave 2 to 3 hours between them
levothyroxine|minerals|1|iron, calcium and antacids hold the thyroid hormone back; leave 4 hours between them
levothyroxine|caffeine|1|coffee holds the thyroid hormone back; wait at least 30 to 60 minutes
iron|minerals|1|calcium and antacids hold iron back; take them at different times
iron|caffeine|1|coffee and tea hold iron back; leave an hour or two between them
isotretinoin|tetracycline|3|the pressure in the head can rise and threaten your sight
sugarlow|alcohol|2|the sugar can drop dangerously, even hours later
sugarlow|betablocker|1|the warning signs of low sugar (racing heart, shaking) can be missing
sugarlow|quinolone|2|the sugar can drop or rise strongly
metformin|alcohol|2|much alcohol makes a rare but dangerous acid build-up more likely
nitroimidazole|alcohol|2|many people get sick, flushed and a racing heart; wait 3 days after the last tablet
paracetamol|alcohol|2|the liver suffers when you drink a lot or often; stay well under the highest dose
methotrexate|alcohol|3|the liver can be damaged for good
steroid|sugarlow|1|steroids raise the sugar; measure more often
pill|antiepileptic|3|the pill may not protect; ask about another method
decongestant|maoi|3|the blood pressure can shoot up
decongestant|raas|1|decongestants raise the blood pressure
decongestant|betablocker|1|decongestants raise the blood pressure
clopidogrel|omeprazole|2|omeprazole and esomeprazole weaken clopidogrel; pantoprazole hardly does
clopidogrel|esomeprazole|2|omeprazole and esomeprazole weaken clopidogrel; pantoprazole hardly does
statin|colchicine|2|muscles can break down
creatine|nsaid|1|with little to drink both burden the kidneys
"""
#: words in the medical file | kind or substance | how bad | why
_ILLS = """
kidney (?:disease|failure)|chronic kidney|\\bckd\\b|renal#nsaid|3|they can make failing kidneys fail completely
kidney (?:disease|failure)|chronic kidney|\\bckd\\b|renal#metformin|2|the dose depends on what the kidneys still filter
ulcer|stomach bleed|gastritis#nsaid|3|the stomach can bleed again
ulcer|stomach bleed|gastritis#aspirin|3|the stomach can bleed again
asthma#nsaid|2|in one of ten people with asthma they set off an attack; if you've taken them without trouble before, that is a good sign
asthma#aspirin|2|in one of ten people with asthma it sets off an attack
asthma#betablocker|3|they can close the airways
heart failure#nsaid|3|water builds up and the heart gets worse
hypertens|high blood pressure|high bp#nsaid|2|they raise the blood pressure
hypertens|high blood pressure|high bp#decongestant|2|cold remedies with a decongestant raise the blood pressure
dengue#nsaid|3|they make bleeding worse
dengue#aspirin|3|it makes bleeding worse
pregnan#nsaid|3|not in the last three months, and before that only when a doctor says so
pregnan#raas|3|they harm the child
pregnan#statin|2|usually stopped in pregnancy
pregnan#isotretinoin|3|it causes severe malformations
pregnan#valproate|3|it causes malformations; never stop it by yourself either, but call your doctor today
pregnan#methotrexate|3|it harms the child
pregnan#tetracycline|3|it harms teeth and bones of the child
liver disease|cirrhosis|hepatitis#paracetamol|2|only in a lower dose set by your doctor
g6pd#hydroxychloroquine|2|red cells can break down
glaucoma#sedative|2|some of them raise the pressure in the eye
epilep|seizure#tramadol|3|it can set off a seizure
diabet#steroid|2|the sugar rises strongly
"""

KIND_OF: dict[str, set[str]] = {}
for _l in _KINDS.strip().splitlines():
    _k, _v = _l.split(":")
    for _s in _v.split(","):
        KIND_OF.setdefault(_s.strip(), set()).add(_k)
BRANDS: dict[str, tuple[str, ...]] = {}
for _l in _BRANDS.strip().splitlines():
    _s, _v = _l.split(":")
    _parts = tuple(x.strip() for x in _s.split("+"))
    for _b in _v.split(","):
        BRANDS[_b.strip()] = _parts
SUBSTANCES = {x for p in BRANDS.values() for x in p} | set(KIND_OF)
PAIRS = [tuple(x.split("|")) for x in _PAIRS.strip().splitlines()]
ILLS = [(x.split("#")[0], *x.split("#")[1].split("|")) for x in _ILLS.strip().replace("\\\\", "\\").splitlines()]
_FORM = re.compile(r"\b(?:tablets?|tabs?|capsules?|caps?|syrup|drops?|injection|inhaler|gel|cream|sr|xr|er|od|dt|mr|forte|mg|mcg|ml|iu|a|an|my|the|some|one|two)\b|\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|ml|iu)\b", re.I)


def clean(name: str) -> str:
    """A medicine's name without strength and form.

    Args:
        name (str): Such as "Tab. Dolo-650 mg".

    Returns:
        str: "dolo 650".
    """
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", _FORM.sub(" ", name.lower())).split())


def inside(name: str) -> tuple[str, ...]:
    """What a medicine is made of.

    Args:
        name (str): A brand or a substance.

    Returns:
        tuple[str, ...]: Its substances; empty when it isn't known.
    """
    c = clean(name)
    tries = dict.fromkeys((c, re.sub(r"\s*\d+$", "", c), re.sub(r"\s+[a-z]{1,2}$", "", re.sub(r"\s*\d+$", "", c))))
    for t in tries:
        if t in BRANDS:
            return BRANDS[t]
        if t in SUBSTANCES:
            return (t,)
    got = tuple(s for s in SUBSTANCES if len(s) > 4 and re.search(rf"\b{re.escape(s)}\b", c))
    return tuple(sorted(got))


def _is(substance: str, what: str) -> bool:
    """Whether a substance is of a kind, or the one named.

    Args:
        substance (str): The name of the medicine.
        what (str): A kind or a substance.

    Returns:
        bool: True if so.
    """
    return substance == what or what in KIND_OF.get(substance, ())


def between(a: Iterable[str], b: Iterable[str]) -> list[dict]:
    """Known trouble between two medicines.

    Args:
        a (Iterable[str]): Substances of the first.
        b (Iterable[str]): Substances of the second.

    Returns:
        list[dict]: ``level``, ``why`` and the two substances, the worst first.
    """
    out: dict[tuple, dict] = {}
    for x in a:
        for y in b:
            if x == y:
                if x not in ("caffeine", "alcohol", "insulin"):
                    out[(x, y, "same")] = {"level": 3, "a": x, "b": y, "why": f"both contain {x}, so you would take it twice" + (" and can pass the highest dose, which destroys the liver" if x == "paracetamol" else "")}
                continue
            for p, q, level, why in PAIRS:
                if _is(x, p) and _is(y, q) or _is(x, q) and _is(y, p):
                    out[(*sorted((x, y)), why)] = {"level": int(level), "a": x, "b": y, "why": why}
    return sorted(out.values(), key=lambda r: -r["level"])


def with_illness(a: Iterable[str], ills: Iterable[str]) -> list[dict]:
    """Known trouble between a medicine and what is in the medical file.

    Args:
        a (Iterable[str]): Its substances.
        ills (Iterable[str]): Conditions.

    Returns:
        list[dict]: ``level``, ``why``, ``a`` and ``ill``.
    """
    out = []
    for x in a:
        for ill in ills:
            for rx, what, level, why in ILLS:
                if _is(x, what) and re.search(rx, ill, re.I):
                    out.append({"level": int(level), "a": x, "ill": ill, "why": why})
    return sorted(out, key=lambda r: -r["level"])


def allergic(a: Iterable[str], allergies: Iterable[str]) -> Optional[str]:
    """The allergy a medicine would set off.

    Args:
        a (Iterable[str]): Its substances.
        allergies (Iterable[str]): From the medical file.

    Returns:
        Optional[str]: The entry, or None.
    """
    for al in allergies:
        low = al.lower()
        mine = {s for w in re.findall(r"[a-z][a-z ]{3,}", low) for s in inside(w)}
        for x in a:
            if x in mine or x in low or "penicillin" in low and _is(x, "penicillin") or re.search(r"nsaid|pain ?killers?", low) and (_is(x, "nsaid") or x == "aspirin") or ("aspirin" in low or mine & {"ibuprofen", "diclofenac"}) and (_is(x, "nsaid") or x == "aspirin") or "sulfa" in low and re.search(r"sulfameth|sulfasal|sulfadia", x):
                return al
    return None
