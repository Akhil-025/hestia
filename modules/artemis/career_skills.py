"""
modules/artemis/career_skills.py

The one skill to prove next for the job you want: real openings are counted, compared with what your resume shows, and the gap that
opens the most doors becomes a project for two weekends. Your resume stays on this computer; only the role and place are searched.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from core import documents
from core.book import book
from core.local_files import need, pick
from core.skills import Skills, listed, plural
from core.think import think

SKILLS = Skills("artemis")
_FILES = (".pdf", ".docx", ".txt", ".md", ".odt")
#: Skill -> how adverts and resumes write it.
VOCABULARY: dict[str, str] = {
    "SolidWorks": r"solid ?works", "CATIA": r"catia", "Creo": r"\bcreo\b|pro[- ]?e(?:ngineer)?\b", "Siemens NX": r"\bnx\b(?! ?os)|unigraphics", "AutoCAD": r"auto ?cad", "Fusion 360": r"fusion ?360", "Ansys": r"\bansys\b", "Abaqus": r"abaqus", "HyperMesh": r"hyper ?(?:mesh|works)",
    "FEA": r"\bfe[am]\b|finite element", "CFD": r"\bcfd\b|computational fluid|openfoam|star[- ]ccm", "GD&T": r"gd ?& ?t|geometric dimension", "tolerance analysis": r"toleranc(?:e|ing) (?:analysis|stack)|stack[- ]up", "DFM": r"\bdfma?\b|design for (?:manufactur|assembly)", "sheet metal": r"sheet ?metal",
    "injection moulding": r"injection mou?ld|plastic (?:part|design)", "casting": r"\bcasting\b", "machining": r"\bmachining\b|\bcnc\b", "welding": r"\bweld", "additive manufacturing": r"additive manufactur|3d print", "FMEA": r"\bd?p?fmea\b", "APQP": r"\bapqp\b|\bppap\b", "Six Sigma": r"six sigma|\bdmaic\b",
    "lean manufacturing": r"\blean\b|kaizen|\b5s\b", "SPC": r"\bspc\b|statistical process", "root cause analysis": r"root cause|\b8d\b", "thermal design": r"thermal (?:design|analysis|management)|heat transfer", "HVAC": r"\bhvac\b", "hydraulics": r"hydraulic|pneumatic", "vibration analysis": r"vibration|\bnvh\b", "fatigue analysis": r"\bfatigue\b",
    "materials selection": r"material(?:s)? selection|metallurgy", "product design": r"product (?:design|development)", "prototyping": r"prototyp", "testing and validation": r"validation|test(?:ing)? (?:plan|procedure|rig)", "BOM management": r"\bbom\b|bill of materials", "PLM": r"\bplm\b|teamcenter|windchill", "SAP": r"\bsap\b", "fuel cells": r"fuel cell|\bpemfc\b|hydrogen",
    "batteries": r"\bbatter(?:y|ies)\b|\bbms\b", "electric vehicles": r"\bevs?\b|electric vehicle|powertrain", "robotics": r"robot|\bros2?\b", "control systems": r"control (?:systems?|engineering|theory)|\bpid\b", "PLC": r"\bplc\b|scada", "embedded systems": r"embedded|firmware|microcontroller|arduino|stm32", "PCB design": r"\bpcb\b|altium|kicad",
    "MATLAB": r"matlab", "Simulink": r"simulink", "Python": r"\bpython\b", "C++": r"c\+\+", "C": r"\bc(?: programming|/c\+\+)", "Java": r"\bjava\b", "JavaScript": r"javascript|\bnode(?:\.js)?\b", "TypeScript": r"typescript", "React": r"\breact\b", "Go": r"\bgolang\b", "Rust": r"\brust\b", "SQL": r"\bsql\b|postgres|mysql",
    "Excel": r"\bexcel\b", "Power BI": r"power ?bi", "Tableau": r"tableau", "statistics": r"statistic", "machine learning": r"machine learning|\bml\b|scikit", "deep learning": r"deep learning|pytorch|tensorflow|neural", "LLMs": r"\bllms?\b|language models?|\brag\b", "computer vision": r"computer vision|opencv", "data analysis": r"data analy",
    "data engineering": r"data (?:engineering|pipeline)|\betl\b|airflow|spark", "Docker": r"docker", "Kubernetes": r"kubernetes|\bk8s\b", "AWS": r"\baws\b|amazon web", "Azure": r"\bazure\b", "Google Cloud": r"\bgcp\b|google cloud", "Linux": r"\blinux\b", "Git": r"\bgit(?:hub|lab)?\b", "CI/CD": r"ci ?/ ?cd|jenkins", "REST APIs": r"rest(?:ful)? api|\bapis\b", "testing software": r"unit test|test automation|selenium|pytest",
    "project management": r"project manag|\bpmp\b", "Agile": r"\bagile\b|\bscrum\b", "stakeholder communication": r"stakeholder", "technical writing": r"technical (?:writing|document)", "customer handling": r"customer (?:facing|handling|interaction)", "vendor management": r"vendor|supplier (?:manag|develop)", "leadership": r"team lead|leadership|mentor", "sales": r"\bsales\b", "marketing": r"\bmarketing\b", "UX design": r"\bux\b|user experience|figma", "accounting": r"accounting|\btally\b", "research": r"\bresearch\b",
}
_RX = {k: re.compile(v, re.I) for k, v in VOCABULARY.items()}
_DID = re.compile(r"\b(?:built|build|designed|developed|made|led|reduced|increased|improved|analy[sz]ed|simulated|optimi[sz]ed|tested|validated|wrote|published|created|implemented|manufactured|modelled|modeled|calculated|automated|won|presented|thesis|project|github\.com|patent|paper)\b", re.I)
_LISTING = re.compile(r"\b(?:job|hiring|vacanc|opening|career|recruit|apply|intern|engineer|developer|manager|analyst|designer)", re.I)


def skills_in(text: str) -> set[str]:
    """The skills a text names.

    Args:
        text (str): An advert or resume.

    Returns:
        set[str]: Their names.
    """
    return {k for k, rx in _RX.items() if rx.search(text)}


def shown(resume: str) -> dict[str, str]:
    """What a resume says about each skill it names.

    Args:
        resume (str): Its text.

    Returns:
        dict[str, str]: Skill to ``proved`` (something was done with it) or ``claimed`` (it is only listed).
    """
    out: dict[str, str] = {}
    for line in re.split(r"\n+|(?<=[.;])\s+", resume):
        for k in skills_in(line):
            # A line that lists many things proves none of them, whatever verb stands in it.
            done = bool(_DID.search(line)) and len(line.split()) > 5 and line.count(",") < 6 and not re.match(r"\W*(?:technical |software |key |core )?(?:skills?|tools?|languages?|software)\b", line, re.I)
            if done or k not in out:
                out[k] = "proved" if done else "claimed"
    return out


def years_in(text: str) -> float:
    """How many years of experience an advert asks for.

    Args:
        text (str): The advert.

    Returns:
        float: The lower number; -1 when it says nothing.
    """
    m = re.search(r"\b(\d{1,2})\s*(?:\+|-|to|–)?\s*\d{0,2}\s*\+?\s*(?:years?|yrs?)\b(?=.{0,40}(?:experience|exp\b))|experience\s*:?\s*(\d{1,2})", text, re.I | re.S)
    return float(m[1] or m[2]) if m else -1.0


@SKILLS.add("artemis_resume_set", r"my (?:resume|cv|r[ée]sum[ée]) is (?:in |at )?(?P<f>.+\.(?:pdf|docx|txt|md|odt)[\"”']?)")
def resume_set(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Remember where your resume is.

    Say, for example: "my resume is resume.pdf".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``f``, the file.

    Returns:
        tuple[str, dict]: What it shows.
    """
    p = need(text, _FILES, "resume")
    got = shown(documents.read(p))
    book("artemis").put("resume", "mine", path=str(p))
    return f"I'll use {p.name}. It shows {plural(sum(v == 'proved' for v in got.values()), 'skill')} with something you did, and names {plural(sum(v == 'claimed' for v in got.values()), 'more', 'more')} without proof.", {"skills": got}


def _project(skill: str, role: str, have: list[str]) -> list[str]:
    """A project for two weekends that proves a skill.

    Args:
        skill (str): The skill.
        role (str): The job.
        have (list[str]): What you can prove already.

    Returns:
        list[str]: Lines: what, the four days, what to publish.
    """
    d = think(f"Design one project that a single person finishes in two weekends (four days) and that proves the skill \"{skill}\" to somebody hiring a {role}. "
              f"They can already show: {listed(have[:8]) or 'nothing yet'}. Free tools only. It must end in something public that can be looked at in five minutes.\n"
              'Form: {"title": "...", "what": "two sentences", "days": ["day 1", "day 2", "day 3", "day 4"], "publish": "...", "proof": "how a stranger sees that it works, with a number"}', lambda x: len(x["days"]) >= 4 and x["title"] and x["publish"])
    if d:
        days = [re.sub(r"^day ?[1-4]\W*", "", str(x), flags=re.I) for x in d["days"][:4]]
        return [f"Project: {d['title']}. {d.get('what') or ''}".strip()] + [f"- Day {i}: {x}" for i, x in enumerate(days, 1)] + [f"Publish: {d['publish']}" + (f" Proof: {d['proof']}" if d.get("proof") else "")]
    return [f"Project: solve one small, real problem with {skill}{' and ' + have[0] if have else ''}, and compare your result with a known answer.", "- Day 1: pick a problem with a published solution, and learn only what it needs.", "- Day 2: get a first complete result, however rough.", "- Day 3: compare it with the known answer and reduce the difference.", "- Day 4: write it up.",
            "Publish: one page with the problem, a picture, the difference in percent, and the files. (This is a general plan; with Ollama running I make one for the role.)"]


@SKILLS.add("artemis_career_gap", r"(?:what|which)(?: one)?(?: skill)? should i (?:prove|learn|show) (?:next )?to (?:(?:become|get a job as|work as) (?:an? )?|be an? )(?P<role>.+?)(?: (?:in|near) (?P<place>[A-Z][\w ]+|remote))?(?:,? (?:with|using) (?P<f>.+))?", r"(?:my )?career gap (?:for|to) (?:an? )?(?P<role2>.+?)(?: in (?P<place2>[\w ]+?))?(?:,? with (?P<f2>.+))?")
def career_gap(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """What current openings for a role ask for, what of it your resume proves, and the one gap to close with a two-weekend project.

    Say, for example: "which skill should I prove next to become a design engineer in Pune".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``role``, ``place`` and ``f``, a resume or other work.

    Returns:
        tuple[str, dict]: The skills in three groups, the gap, the project and the links.

    Raises:
        ValueError: Without a resume, or when too few openings can be read.
    """
    role, place = (m.get("role") or m.get("role2") or "").strip(), (m.get("place") or m.get("place2") or "").strip()
    named = pick(m.get("f") or m.get("f2") or "", _FILES) if m.get("f") or m.get("f2") else None
    kept = book("artemis").one("resume", "mine")
    paths = [p for p in (named, Path(kept["path"]) if kept else None) if p and p.is_file()]
    if not paths:
        raise ValueError("Which file is your resume? Say \"my resume is resume.pdf\"")
    mine = shown("\n".join(documents.read(p) for p in dict.fromkeys(paths)))
    asks = [f"{role} jobs {place}".strip(), f"{role} job opening {place} requirements skills".strip(), f"{role} hiring {place} apply".strip(), f"{role} vacancy {place} experience years".strip()]
    found: dict[str, dict] = {}
    for q in asks:
        for r in ar.queries.ask("prometheus", "web_results", {"q": q, "n": 12, "time": "m"}, default=None) or []:
            if _LISTING.search(f"{r['title']} {r['snippet']}"):
                found.setdefault(r["url"].split("#")[0], r)
    if not found:
        raise ValueError(f"I found no openings for {role}{' in ' + place if place else ''}. Prometheus may have no internet, or the role has another name")
    rows = list(found.values())[:25]

    def full(r: dict) -> str:
        """An opening with the text of its page, when it opens.

        Args:
            r (dict): The search result.

        Returns:
            str: The text.
        """
        got = ar.queries.ask("prometheus", "page_text", {"url": r["url"], "most": 9000}, default=None) or {}
        return f"{r['title']}\n{r['snippet']}\n{got.get('text') or ''}"
    with ThreadPoolExecutor(5) as pool:
        texts = list(pool.map(full, rows))
    own = skills_in(role)                                          # "Python developer" says nothing by asking for Python
    asked = [(r, t, skills_in(t) - own) for r, t in zip(rows, texts)]
    useful = [x for x in asked if x[2]]
    if len(useful) < 3:
        raise ValueError(f"Only {plural(len(useful), 'opening names', 'openings name')} skills I can count, too few to conclude anything. Try the role's usual name")
    count = Counter(k for _, _, s in useful for k in s)
    top = [(k, n) for k, n in count.most_common(14) if n >= 2 or len(useful) < 6]
    n = len(useful)
    proved, claimed, gaps = ([(k, c) for k, c in top if mine.get(k, "") == state] for state in ("proved", "claimed", ""))
    if not gaps and not claimed:
        pickd, why = "", ""
    else:
        # A gap counts fully; something you have but can't show is quicker to prove, and counts as much when it is asked for as often.
        pickd = max(gaps + claimed, key=lambda x: (x[1], x in claimed))[0]
        why = "you name it but show nothing you did with it" if any(k == pickd for k, _ in claimed) else "your resume doesn't mention it"
    share = sum(c for _, c in proved) / max(1, sum(c for _, c in top))
    need_years = [y for y in (years_in(t) for _, t, _ in useful) if y >= 0]
    lines = [f"{n} current openings for {role}{' in ' + place if place else ''} name skills. How often each comes up:"]
    for head, some in (("You can prove", proved), ("You have, but can't show", claimed), ("Real gaps", gaps)):
        lines.append(f"{head}: " + (", ".join(f"{k} ({c} of {n})" for k, c in some) if some else "none") + ".")
    if pickd:
        also = sum(pickd in s and all(mine.get(k) == "proved" or k == pickd or count[k] < 0.3 * n for k in s) for _, _, s in useful)
        lines.append(f"Prove {pickd} next: {count[pickd]} of {n} ask for it, and {why}." + (f" For {plural(also, 'opening')} it is the only common thing missing." if also else ""))
        lines += _project(pickd, role, [k for k, _ in proved])
    else:
        lines.append("Your resume proves everything they commonly ask for. Apply now instead of learning more.")
    if share < 0.4:
        lines.append(f"Honestly, this role is a stretch today: you can prove {share:.0%} of what is asked for. " + (f"{listed([k for k, _ in (claimed + gaps)[:3]])} would change that." if claimed or gaps else ""))
    if need_years:
        lines.append(f"Half of those that say so ask for {statistics.median(need_years):.0f} years or more. No project replaces that; look for the ones that ask for less.")
    lines += ["Openings:"] + [f"- {r['title'][:90]} {r['url']}" for r, _, _ in asked]
    lines.append(("" if len(rows) >= 25 else f"I found {len(rows)}, not 25. ") + "I count known skill words, so an unusual one can be missed, and some pages list several jobs. I added nothing to your experience.")
    return "\n".join(lines), {"role": role, "openings": len(rows), "counted": n, "proved": proved, "claimed": claimed, "gaps": gaps, "next": pickd, "share": round(share, 2)}
