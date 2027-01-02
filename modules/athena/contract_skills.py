"""
modules/athena/contract_skills.py

A contract read from your side: what you give and get, the clauses that carry the most risk with their exact words, what a normal
contract would have and this one hasn't, and what to ask a lawyer. The file stays on this computer, and it is no legal advice.
"""
from __future__ import annotations

import re
from typing import Any

from core import documents
from core.local_files import need
from core.skills import Skills, listed, plural
from core.think import think
from core.untrusted import fence

SKILLS = Skills("athena")
#: "for eleven months", "a term of 2 (two) years", "until 31 December 2027".
_LASTS = r"\b(?:term|period|duration|valid|runs?|lease|agreement|contract|engage\w*|commenc\w+|effective)\b[^.]{0,90}\b(?:(?:for|of|is|be)\b[^.]{0,30}\b(?:\d+|one|two|three|four|five|six|nine|ten|eleven|twelve|eighteen)\b[^.]{0,20}\b(?:months?|years?|weeks?)|(?:until|till|to|ends? on|expires? on)\s+(?:the )?\d{1,2}(?:st|nd|rd|th)?\b[^.]{0,12}\b\d{4})"
#: What it is, how it is written, weight, why it matters, what to ask for.
RISKS: tuple[tuple[str, str, int, str, str], ...] = (
    ("Automatic renewal", r"(?:automatic(?:ally)?|deemed to)\s+(?:be\s+)?(?:renew|extend)\w*|(?:renew|extend)(?:s|ed)?\s+automatically|auto-?renew", 8, "You stay bound, and keep paying, if you miss one date.", "Renewal only when both agree in writing, or a reminder 30 days before."),
    ("Costs without a limit", r"(?:unlimited|without (?:any )?limit|uncapped|no (?:cap|limit)|full extent of)[^.]{0,80}(?:liab|indemn|damage|loss|cost)|(?:liab|indemn)\w*[^.]{0,80}(?:unlimited|without (?:any )?limit|uncapped)|(?:all|any) (?:and all )?(?:costs?|expenses?|charges?|losses)[^.]{0,60}(?:shall|will|must) be (?:borne|paid|reimbursed)", 10, "One bad event could cost you more than the whole contract is worth.", "A cap, such as the fees paid in the last 12 months."),
    ("You cover their losses", r"\bindemnif\w+|hold harmless", 7, "You pay when somebody else makes a claim against them, lawyers included.", "Only for harm you caused by your own fault, for both sides, and with a cap."),
    ("They can change it alone", r"(?:at (?:its|their|his|the (?:company|client|landlord|owner|employer|licensor)'?s?) sole discretion|reserves? the right to (?:change|modify|amend|revise|increase)|may (?:change|modify|amend|revise|increase)[^.]{0,80}(?:at any time|without (?:prior )?(?:notice|consent)))", 8, "What you sign today may not be what you have next year.", "Changes only in writing, signed by both, or a right to leave without cost when they change it."),
    ("Your work becomes theirs", r"(?:assigns?|transfers?|vests?)[^.]{0,120}(?:intellectual property|copyright|inventions?|work product|rights?,? title)|work (?:made )?for hire|(?:intellectual property|inventions?|work product)[^.]{0,120}(?:belongs?|vests?|(?:sole|exclusive) property)", 8, "You may lose what you made, sometimes also what you made before or in your own time.", "Ownership passes only for work made under this contract, only once it is paid, and never for what you had before."),
    ("You may not work for others", r"non-?compet\w*|shall not[^.]{0,80}(?:compete|engage in (?:any )?(?:similar|competing|other)|work for (?:any )?(?:other|competitor))|exclusiv(?:e|ely|ity)\b[^.]{0,60}(?:services?|work|basis)", 7, "It can close off your next job or customer.", "Strike it, or name the few competitors, a short time and a place."),
    ("Penalties", r"\bpenalt(?:y|ies)\b|liquidated damages|late (?:fee|charge|payment)[^.]{0,60}(?:%|per cent|percent)|interest (?:at|of)[^.]{0,30}(?:%|per cent|percent)|forfeit\w*", 6, "Small delays can become expensive.", "A grace period of 7 to 15 days, and a highest amount."),
    ("Locked in", r"lock-?in|minimum (?:term|period|commitment)|(?:may not|shall not|cannot) (?:be )?terminat\w*[^.]{0,80}(?:before|until|during|prior)|foreclos\w+", 7, "You can't leave early, or only by paying.", "A way out with notice after a few months."),
    ("Late payment to you", r"(?:pay|payment|paid)[^.]{0,80}\b(?:6[0-9]|7[0-9]|8[0-9]|9[0-9]|1[0-9]{2})\s*(?:\(\w+(?: \w+)?\)\s*)?days", 5, "You finance them for months.", "Payment within 30 days, with interest after that."),
    ("Paid only if somebody else is happy", r"(?:pay|payment|fees?)[^.]{0,120}(?:subject to|only (?:upon|after|if)|contingent|conditional)[^.]{0,80}(?:satisf|approv|accept|receipt of payment)", 6, "Your money depends on something you don't control.", "Accepted unless they object with reasons within 10 days."),
    ("Secrecy without an end", r"confidential\w*[^.]{0,200}(?:perpetu|indefinite|forever|surviv\w+[^.]{0,60}(?:without limit|indefinitely))", 4, "You stay bound for life.", "An end after 2 to 5 years, except for real trade secrets."),
    ("Disputes far away or without a court", r"(?:exclusive )?jurisdiction (?:of|in|at)[^.]{2,80}|\barbitrat\w+[^.]{0,120}", 4, "Claiming your right can cost more than it is worth.", "Courts or arbitration where you are, and costs shared."),
    ("Your deposit", r"(?:deposit|advance)[^.]{0,100}(?:non-?refundable|forfeit|deduct|adjust|retain|withh)", 5, "Money you've handed over is hard to get back.", "Back within 30 days, with a written list of any deductions."),
    ("They may pass it on", r"(?:may|entitled to|right to) (?:freely )?(?:assign|sub-?contract|transfer)[^.]{0,100}(?:without|to any)", 3, "You may end up with a partner you didn't choose.", "Only with your written consent."),
    ("They may come in or look", r"(?:right to|may) (?:enter|inspect|audit)[^.]{0,100}(?:at any time|without (?:prior )?notice)", 4, "They can turn up unannounced.", "Only with 24 to 48 hours' notice and at normal times."),
)
_END = re.compile(r"[^.;\n]*\b(?:terminat\w+|cancel\w*|notice period)\b[^.;\n]*", re.I)
#: What a normal contract has: name, how it is written, for whom it matters, why.
USUAL: tuple[tuple[str, str, str], ...] = (
    ("how you can end it", r"terminat|cancel", "Without it you may be bound until the last day."),
    ("a limit on what you can owe", r"(?:liabilit\w+)[^.]{0,160}(?:not exceed|limited to|cap(?:ped)?|maximum|aggregate)", "Without a limit the law decides, and that can be the whole loss."),
    ("when money is paid", r"(?:within|before|by|on or before)[^.]{0,40}(?:days?|month|date)[^.]{0,80}(?:invoice|pay)|pay(?:ment|able)?[^.]{0,80}(?:within|on or before|every month|monthly|in advance|due)", "Without a day nothing is ever late."),
    ("how long it lasts", _LASTS, "Nobody can say when it is over."),
    ("which law and place count", r"governing law|governed by|laws? of|jurisdiction", "Every dispute begins with a dispute about where."),
    ("how changes are made", r"amend\w*[^.]{0,80}(?:writing|written|signed|mutual)|(?:writing|written)[^.]{0,60}(?:amend|modif)", "A chat message could change your terms."),
    ("what happens in events nobody controls", r"force majeure|act of god|beyond (?:its|their|the) (?:reasonable )?control", "You could owe damages for a flood."),
)
_WORK = (("who owns the work", r"intellectual property|copyright|ownership|work product", "It will be argued about when it is worth something."), ("secrecy for both sides", r"confidential", "What you tell them may travel."))
_NO = re.compile(r"\b(?:shall|will|does|do|may) not (?:be )?(?:automatic|renew|auto|unlimited)|\bno (?:automatic|penalt|interest)|\bnot (?:be )?(?:liable|subject)", re.I)


def _plain(t: str) -> str:
    """The same text, letter for letter as long, with full stops only where a sentence ends: not in "Rs. 25,000", "24.5" or "Pvt. Ltd.".

    Args:
        t (str): A clause.

    Returns:
        str: It, with a middle dot in those places.
    """
    return re.sub(r"\b(Rs|INR|No|Nos|Mr|Mrs|Ms|Dr|M/s|Ltd|Pvt|Co|Inc|Smt|Shri|viz|etc|i\.e|e\.g)\.", lambda m: m[0][:-1] + "\u00b7", re.sub(r"(?<=\d)\.(?=\d)", "\u00b7", t), flags=re.I)


def clauses(text: str) -> list[tuple[str, str]]:
    """A contract in its clauses.

    Args:
        text (str): The whole text.

    Returns:
        list[tuple[str, str]]: The number or heading, and the words of each.
    """
    out: list[tuple[str, str]] = []
    for part in re.split(r"\n\s*\n|\n(?=\s*(?:#+\s|\d{1,2}(?:\.\d{1,2})*[.)]?\s+\S|\(?[a-z]\)\s|clause\s+\d|article\s+\w+))", text, flags=re.I):
        t = " ".join(part.replace("#", " ").replace("**", "").split())
        if len(t) < 3:
            continue
        m = re.match(r"(?:clause\s+|article\s+)?(\d{1,2}(?:\.\d{1,2})*)[.)]?\s+", t, re.I)
        out.append((m[1] if m else out[-1][0] if out else "", t))
    return out


def _sentence(t: str, at: int, end: int) -> str:
    """The sentence around a place, in its exact words.

    Args:
        t (str): The clause.
        at (int): Where the passage begins.
        end (int): Where it ends.

    Returns:
        str: The sentence, shortened with "..." when very long.
    """
    flat = _plain(t)
    a = max((m.end() for m in re.finditer(r"(?<=[\w)\]])[.;]\s+(?=[A-Z(])", flat[:at + 1])), default=0)
    m = re.search(r"[.;](?:\s|$)", flat[end:])
    s = t[a:end + m.start() + 1 if m else len(t)].strip()
    return s if len(s) <= 420 else ("..." if at - a > 150 else "") + s[max(0, at - a - 150):end - a + 200].strip() + "..."


def risks(text: str, role: str = "") -> list[dict]:
    """The risky clauses, the heaviest first.

    Args:
        text (str): The contract.
        role (str): What you are, such as ``tenant``; clauses that bind you by name weigh more. Optional.

    Returns:
        list[dict]: ``name``, ``clause``, ``words``, ``why``, ``ask`` and ``weight``.
    """
    out, parts = [], clauses(text)
    for name, rx, weight, why, ask in RISKS:
        best = None
        for no, t in parts:
            for m in re.finditer(rx, _plain(t), re.I):
                s = _sentence(t, m.start(), m.end())
                if _NO.search(s) and name in ("Automatic renewal", "Costs without a limit", "Penalties"):
                    continue
                w = weight + (2 if role and re.search(rf"\b(?:the )?{re.escape(role)}\b[^.]{{0,40}}\b(?:shall|must|will|agrees?|hereby)\b", s, re.I) else 0)
                if best is None or w > best["weight"]:
                    best = {"name": name, "clause": no, "words": s, "why": why, "ask": ask, "weight": w}
        if best:
            out.append(best)
    out += one_sided(parts, role)
    return sorted(out, key=lambda r: -r["weight"])


def one_sided(parts: list[tuple[str, str]], role: str) -> list[dict]:
    """Whether only the other side may end it.

    Args:
        parts (list[tuple[str, str]]): The clauses.
        role (str): What you are.

    Returns:
        list[dict]: One entry, or none.
    """
    can: dict[str, tuple[str, str]] = {}
    for no, t in parts:
        for m in re.finditer(r"\b(?:the )?(either party|both parties|company|client|customer|buyer|seller|supplier|vendor|contractor|consultant|service provider|freelancer|tenant|lessee|landlord|lessor|owner|licensor|licensee|employer|employee|borrower|lender)\b[^.]{0,60}\b(?:may|can|shall (?:be entitled|have the right)|reserves the right|is entitled)\b[^.]{0,60}\bterminat", _plain(t), re.I):
            can.setdefault(m[1].lower(), (no, _sentence(t, m.start(), m.end())))
    alike = {"tenant": "lessee", "lessee": "tenant", "landlord": "lessor", "lessor": "landlord", "contractor": "consultant", "consultant": "contractor", "buyer": "customer", "customer": "buyer"}
    mine = {role.lower(), alike.get(role.lower(), role.lower())} - {""}
    if not can or {"either party", "both parties"} & set(can) or mine & set(can) or len(can) > 1 and not mine:
        return []
    who, (no, words) = next(iter(can.items()))
    return [{"name": "Only they can end it", "clause": no, "words": words, "why": f"The {who} can walk away and I find no such right for you.", "ask": "The same right for you, with the same notice.", "weight": 9}]


def missing(text: str, work: bool) -> list[tuple[str, str]]:
    """What a normal contract has and this one hasn't.

    Args:
        text (str): The contract.
        work (bool): Whether something is made under it, so that ownership matters.

    Returns:
        list[tuple[str, str]]: What, and why it matters.
    """
    flat = _plain(" ".join(text.split()))
    return [(n, why) for n, rx, why in (*USUAL, *(_WORK if work else ())) if not re.search(rx, flat, re.I)]


@SKILLS.add("athena_contract_review", r"(?:read|review|check|go through|explain) (?:this |my |the )?(?:[\w-]+ ){0,2}(?:contract|agreement|lease|nda|offer letter|terms sheet)\b(?P<rest>.*)")
def contract_review(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Read a contract from your side: a plain summary, the riskiest clauses in their exact words with the change to ask for, what is missing, and questions for a lawyer.

    Say, for example: "review the contract lease.pdf, I am the tenant" or "read my contract offer.docx as the contractor in Maharashtra".

    Args:
        at (Any): Athena.
        text (str): The request with the file's name.
        m (dict): ``rest`` of it.

    Returns:
        tuple[str, dict]: The review.

    Raises:
        ValueError: When the file holds too little text.
    """
    p = need(text, (".pdf", ".docx", ".txt", ".md", ".odt", ".rtf"), "contract")
    rest = (m.get("rest") or "").replace(p.name, " ")
    who = re.search(r"\b(?:i am|i'm|as|for) (?:the |an? )?(buyer|customer|client|seller|supplier|vendor|contractor|consultant|freelancer|service provider|tenant|lessee|landlord|lessor|employee|employer|licensee|licensor|borrower|lender|intern)\b", rest, re.I)
    where = re.search(r"\bin ([A-Z][\w]+(?: [A-Z][\w]+)?)\s*[.?]?$", rest)
    role, body = who[1].lower() if who else "", documents.read(p)
    if len(body.split()) < 60:
        raise ValueError(f"{p.name} holds hardly any text. If it is a scan, let me read the text in the pictures first")
    found, flat = risks(body, role), " ".join(body.split())
    work = role in ("contractor", "consultant", "freelancer", "employee", "service provider", "intern", "supplier") or bool(re.search(r"\b(?:services|deliverables|work product)\b", flat, re.I))
    gone = missing(body, work)
    sums = list(dict.fromkeys(" ".join(x.split()) for x in re.findall(r"(?:₹|\bRs\.?|\bINR|\$|€|£)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|crores?|per \w+|/-|/ ?\w+))?", flat, re.I)))[:6]
    at_ = re.search(_LASTS, _plain(flat), re.I)
    lasts = _sentence(flat, at_.start(), at_.end()) if at_ else ""
    ends = [e for _, t in clauses(body) for e in _END.findall(t) if len(e.split()) > 5]
    d = think(f"Explain this contract to a friend{f', who is the {role}' if role else ''}. Use only what is written; when something isn't there, say \"it doesn't say\".\n" + fence(body, "the contract", 14000)
              + '\nForm: {"give": "what they give", "get": "what they get", "lasts": "how long", "out": "how they get out"}. One plain sentence each, no legal words.', lambda x: all(x[k] for k in ("give", "get", "lasts", "out")), most=700)
    lines = [f"{p.name}, read as the {role}." if role else f"{p.name}. Tell me your side (\"I am the tenant\") and I weigh it from there."]
    if d:
        lines += [f"You give: {d['give']}", f"You get: {d['get']}", f"It lasts: {d['lasts']}", f"Getting out: {d['out']}"]
    else:
        lines += ["Amounts in it: " + (listed(sums) if sums else "none that I can see") + ".", "How long: " + (f"\"{lasts[:260]}\"" if lasts else "it doesn't say clearly."), "Getting out: " + (f"\"{ends[0].strip()[:260]}\"" if ends else "it doesn't say.")]
    if found:
        lines.append("What could cost you, the heaviest first:")
        for i, r in enumerate(found[:8], 1):
            lines += [f"{i}. {r['name']}" + (f" (clause {r['clause']})" if r["clause"] else ""), f"   It says: \"{r['words']}\"", f"   In real life: {r['why']}", f"   Ask for: {r['ask']}"]
        if len(found) > 8:
            lines.append(f"Also look at: {listed([r['name'].lower() for r in found[8:]])}.")
    else:
        lines.append("I found none of the usual risky clauses. That isn't proof that there are none.")
    if gone:
        lines.append("What I'd expect and don't find:")
        lines += [f"- {n[:1].upper() + n[1:]}. {why}" for n, why in gone]
    ask = [f"Is {'clause ' + r['clause'] if r['clause'] else 'the part'} on \"{r['name'].lower()}\" valid as it is written, and what is usual instead?" for r in found[:3]] + ([f"What applies by law, since it says nothing about {listed([n for n, _ in gone[:2]])}?"] if gone else []) + ["Does it have to be stamped or registered, and who pays for that?"]
    lines += [f"Ask a lawyer{' in ' + where[1] if where else ' where you are'}:"] + [f"- {q}" for q in ask]
    lines.append("I used only what is in the file and went by wording, so a risk written in unusual words can be missed. This isn't legal advice.")
    return "\n".join(lines), {"file": str(p), "role": role, "risks": found, "missing": [n for n, _ in gone], "questions": ask, "summary": d or {}}
