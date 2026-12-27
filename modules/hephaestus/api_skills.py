"""
modules/hephaestus/api_skills.py

Reference data for engineering and programming: substances, crystals, electronic parts, exact answers from Wolfram Alpha, versions
of software and how long they are kept safe, GitHub, Stack Overflow and Hacker News.
"""
from __future__ import annotations

import html
import re
import urllib.parse
from datetime import date
from typing import Any, Optional

from core import api_hub as hub
from core.skills import Skills, listed, plural

SKILLS = Skills("hephaestus")


@SKILLS.add("hephaestus_substance", r"(?:what are )?(?:the )?(?:chemical |physical )?properties of (?:the )?(?:substance |chemical |compound )(?P<s>[\w ,'()-]+)", r"(?:look up |tell me about )(?:the )?(?:substance|chemical|compound) (?P<s2>[\w ,'()-]+)", r"(?:what(?:'s| is) )?(?:the )?(?:molar mass|molecular weight|boiling point|melting point|flash point|chemical formula) of (?P<s3>[\w ,'()-]+)", r"how (?:dangerous|toxic|flammable) is (?P<s4>[\w ,'()-]+)")
def substance(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Formula, molar mass, boiling and melting point, density and hazards of a substance, from PubChem.

    Say, for example: "properties of the compound methanol".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``s`` is the substance.

    Returns:
        tuple[str, dict]: Its properties.

    Raises:
        ValueError: When PubChem doesn't know it.
    """
    name = next((m[k] for k in ("s", "s2", "s3", "s4") if m.get(k)), "").strip()
    if not name:
        raise ValueError("Which substance? For example \"properties of the compound methanol\"")
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/"
    d = hub.get("pubchem", f"{base}pug/compound/name/{urllib.parse.quote(name, safe='')}/property/MolecularFormula,MolecularWeight,IUPACName/JSON", ttl=86400 * 30)
    if not d:
        raise ValueError(f"PubChem has no substance called {name}. An alloy or a plastic isn't one; ask for the material instead")
    p = d["PropertyTable"]["Properties"][0]
    found: dict[str, str] = {}

    def walk(sections: list) -> None:
        """Collect the first value under the headings we want.

        Args:
            sections (list): PubChem's tree.
        """
        for s in sections or []:
            head = s.get("TOCHeading", "")
            if head in ("Boiling Point", "Melting Point", "Density", "Flash Point", "Autoignition Temperature", "GHS Classification", "Solubility", "Vapor Pressure") and head not in found:
                values = [x.get("Value") or {} for x in s.get("Information") or []]
                words = [t.get("String", "") for v in values for t in v.get("StringWithMarkup") or []]
                nums = [f"{v['Number'][0]:g} {v.get('Unit', '')}".strip() for v in values if v.get("Number")]
                if head == "GHS Classification":
                    words = list(dict.fromkeys(re.sub(r"\s*\[.*|\s*\(\d.*?%\)", "", w) for w in words if re.match(r"H\d{3}", w)))
                    found[head] = "; ".join(words[:6])
                else:
                    metric = next((w for w in words if re.search(r"°C|g/cu ?cm|g/cm|kPa|mg/L|g/L", w)), "")
                    found[head] = (metric or next(iter(words + nums), ""))[:160]
            walk(s.get("Section"))
    for heading in ("Chemical and Physical Properties", "Safety and Hazards"):
        try:
            doc = hub.get("pubchem", f"{base}pug_view/data/compound/{p['CID']}/JSON", {"heading": heading}, ttl=86400 * 30)
        except ValueError:
            continue
        walk(((doc or {}).get("Record") or {}).get("Section"))
    lines = [f"{name[0].upper() + name[1:]}: {p['MolecularFormula']}, {float(p['MolecularWeight']):g} g/mol" + (f" ({p['IUPACName']})" if p.get("IUPACName") and p["IUPACName"].lower() != name.lower() else "") + "."]
    lines += [f"- {k}: {v}" for k, v in found.items() if v and k != "GHS Classification"]
    if found.get("GHS Classification"):
        lines.append(f"- Hazards: {found['GHS Classification']}")
    lines.append(f"https://pubchem.ncbi.nlm.nih.gov/compound/{p['CID']}. The safety data sheet of your supplier is what counts.")
    return "\n".join(lines), {"cid": p["CID"], "formula": p["MolecularFormula"], "molar_mass": float(p["MolecularWeight"]), **{k.lower().replace(" ", "_"): v for k, v in found.items()}}


@SKILLS.add("hephaestus_crystal", r"(?:look up |search )?(?:the )?materials project (?:data |entry |for |on |about )*(?P<f>[A-Z][A-Za-z0-9().]*)", r"(?:crystal|calculated|computed) (?:data|properties) (?:of|for) (?P<f2>[A-Z][A-Za-z0-9().]*)")
def crystal(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the Materials Project calculated for a crystal.

    Say, for example: "materials project LiFePO4".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``f`` is the formula.

    Returns:
        tuple[str, dict]: The most stable forms.

    Raises:
        ValueError: When there is none.
    """
    f = m.get("f") or m.get("f2") or ""
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*|[().])+", f):
        raise ValueError("Give the formula with its capitals, for example \"materials project LiFePO4\"")
    d = hub.get("materialsproject", "https://api.materialsproject.org/materials/summary/", {"formula": f, "_fields": "material_id,formula_pretty,density,band_gap,energy_above_hull,symmetry,bulk_modulus,shear_modulus,is_stable", "_limit": 30}, ttl=86400, timeout=25) or {}
    rows = sorted(d.get("data") or [], key=lambda r: r.get("energy_above_hull") if r.get("energy_above_hull") is not None else 9)
    if not rows:
        raise ValueError(f"The Materials Project has nothing for {f}")
    lines = [f"{rows[0]['formula_pretty']}, calculated by the Materials Project, most stable first:"]
    for r in rows[:3]:
        k, g = ((r.get(x) or {}).get("vrh") for x in ("bulk_modulus", "shear_modulus"))
        e = f", E about {9 * k * g / (3 * k + g):.0f} GPa" if k and g and k > 0 and g > 0 else ""
        lines.append(f"- {r['material_id']}, {(r.get('symmetry') or {}).get('symbol', '?')}: {r['density']:.2f} g/cm³, band gap {r['band_gap']:.2f} eV{e}" + (", stable" if r.get("is_stable") else f", {1000 * (r.get('energy_above_hull') or 0):.0f} meV above stable"))
    lines.append("These come from quantum calculations of a perfect crystal; a real part has grains, pores and dirt, and calculated band gaps are usually too small.")
    return "\n".join(lines), {"materials": rows[:10]}


@SKILLS.add("hephaestus_wolfram", r"(?:ask |use )?wolfram(?: ?alpha)?(?: (?:for|to|about|what is|what's))? (?P<q>.+)")
def wolfram(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """An exact answer from Wolfram Alpha.

    Say, for example: "ask wolfram the moment of inertia of a hollow sphere".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q`` is the question.

    Returns:
        tuple[str, dict]: The answer.

    Raises:
        ValueError: When it has none.
    """
    if not m.get("q"):
        raise ValueError("What should I ask? For example \"ask wolfram the moment of inertia of a hollow sphere\"")
    try:
        out = hub.get("wolfram", "https://www.wolframalpha.com/api/v1/llm-api", {"input": m["q"], "maxchars": 1500, "units": "metric"}, ttl=86400, kind="text", timeout=30)
    except ValueError as exc:
        if "error 501" in str(exc):
            raise ValueError("Wolfram Alpha doesn't understand that. Short and exact wording works best") from exc
        raise
    return str(out or "").strip(), {"question": m["q"]}


@SKILLS.add("hephaestus_part", r"(?:find|look up|search)(?: for)? (?:the |an? )?(?:electronic )?(?:part|component|chip)(?: number)? (?P<p>.+)", r"(?:price|stock|datasheet|data sheet) (?:of|for) (?:the )?(?:part|component|chip) (?P<p2>.+)")
def part(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Electronic parts at Mouser: price, stock, data sheet.

    Say, for example: "find the part STM32F103".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``p`` is the part.

    Returns:
        tuple[str, dict]: Electronic parts at Mouser: price, stock, data sheet.

    Raises:
        ValueError: When there is none.
    """
    want = m.get("p") or m.get("p2") or ""
    if not want:
        raise ValueError("Which part? For example \"find the part STM32F103\"")
    d = hub.get("mouser", "https://api.mouser.com/api/v1/search/keyword", body={"SearchByKeywordRequest": {"keyword": want, "records": 5, "startingRecord": 0}}, ttl=3600) or {}
    if d.get("Errors"):
        raise ValueError(f"Mouser says: {d['Errors'][0].get('Message', 'something is wrong')}")
    rows = [{"part": p.get("ManufacturerPartNumber"), "maker": p.get("Manufacturer"), "what": p.get("Description"), "stock": p.get("Availability") or "not in stock", "price": ((p.get("PriceBreaks") or [{}])[0]).get("Price"), "sheet": p.get("DataSheetUrl"), "url": p.get("ProductDetailUrl")} for p in (d.get("SearchResults") or {}).get("Parts") or []]
    if not rows:
        raise ValueError(f"Mouser has nothing for {want}")
    return "\n".join(f"- {r['part']} ({r['maker']}): {r['what']}. {r['price'] or 'No price'} each, {r['stock']}. {r['sheet'] or r['url']}" for r in rows), {"parts": rows}


@SKILLS.add("hephaestus_package_version", r"(?:what(?:'s| is) )?(?:the )?(?:latest|newest|current) (?:version|release) of (?:the )?(?:(?:python|npm|node|javascript) )?(?:package |library )?(?P<p>@?[\w./-]+)(?: (?:on|from|in) (?P<r>npm|pypi|python|node|javascript))?")
def package_version(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The newest version of a package or program.

    Say, for example: "latest version of numpy".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``p`` is the package.

    Returns:
        tuple[str, dict]: The version and when it came.

    Raises:
        ValueError: When nobody knows it.
    """
    p = m.get("p", "").strip()
    if not p:
        raise ValueError("Which package? For example \"latest version of numpy\"")
    npm = bool(re.search(r"\b(?:npm|node|javascript)\b", text, re.I)) or p.startswith("@")
    if not npm:
        d = hub.get("pypi", f"https://pypi.org/pypi/{urllib.parse.quote(p, safe='')}/json", ttl=1800)
        if d:
            i = d["info"]
            files = d.get("urls") or []
            day = files[0]["upload_time"][:10] if files else ""
            try:
                import importlib.metadata
                here = importlib.metadata.version(p)
            except Exception:
                here = ""
            return f"{i['name']} {i['version']}" + (f", from {day}" if day else "") + (f", needs Python {i['requires_python']}" if i.get("requires_python") else "") + "." + (f" You have {here} here" + (", the newest." if here == i["version"] else ".") if here else "") + f" {i.get('summary') or ''}".rstrip(), {"package": i["name"], "version": i["version"], "installed": here, "from": "PyPI"}
        cycle = _cycles(p.lower())
        if cycle:
            return f"{p} {cycle[0]['latest']}, from {cycle[0].get('latestReleaseDate', 'an unknown day')}.", {"package": p, "version": cycle[0]["latest"], "from": "endoflife.date"}
    d = hub.get("npm", f"https://registry.npmjs.org/-/package/{urllib.parse.quote(p, safe='@')}/dist-tags", ttl=1800)
    if d and d.get("latest"):
        return f"{p} {d['latest']} on npm" + (f"; the next one is {d['next']}" if d.get("next") else "") + ".", {"package": p, "version": d["latest"], "from": "npm"}
    raise ValueError(f"Neither PyPI nor npm has a package called {p}")


def _cycles(product: str) -> Optional[list]:
    """The versions of a program at endoflife.date.

    Args:
        product (str): Its name.

    Returns:
        Optional[list]: The newest first, or None.
    """
    name = {"node": "nodejs", "node.js": "nodejs", "postgres": "postgresql", "windows 11": "windows", "windows 10": "windows", "java": "oracle-jdk", "mac os": "macos", "k8s": "kubernetes", "home assistant": ""}.get(product, product.replace(" ", "-"))
    return hub.get("endoflife", f"https://endoflife.date/api/{urllib.parse.quote(name, safe='')}.json", ttl=86400) if name else None


@SKILLS.add("hephaestus_still_supported", r"is (?P<p>[a-z][\w .+-]*?) (?P<v>\d[\w.]*) still (?:supported|safe|maintained|getting updates)(?: to use)?", r"when does (?:support (?:for|of) )?(?P<p2>[a-z][\w .+-]*?) (?P<v2>\d[\w.]*) (?:end|expire|run out|reach end of life|stop getting updates)")
def still_supported(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether a version of a program still gets security updates.

    Say, for example: "is python 3.10 still supported".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``p`` is the program, ``v`` the version.

    Returns:
        tuple[str, dict]: The answer.

    Raises:
        ValueError: When it isn't known.
    """
    p, v = (m.get("p") or m.get("p2") or "").strip().lower(), m.get("v") or m.get("v2") or ""
    if not p or not v:
        raise ValueError("Which program and version? For example \"is python 3.10 still supported\"")
    rows = _cycles(p)
    if not rows:
        raise ValueError(f"endoflife.date doesn't follow {p}")
    row = next((r for n in range(len(v.split(".")), 0, -1) for r in rows if str(r["cycle"]).lower() == ".".join(v.split(".")[:n])), None) or next((r for r in rows if str(r["cycle"]).startswith(v)), None)
    if not row:
        raise ValueError(f"There is no {p} {v}. The newest is {rows[0]['cycle']}")
    end, today = row.get("eol"), date.today().isoformat()
    over = end is True or (isinstance(end, str) and end < today)
    said = f"since {end}" if isinstance(end, str) else ""
    newest = f" The newest is {rows[0]['cycle']} ({rows[0]['latest']})." if rows[0]["cycle"] != row["cycle"] else ""
    if over:
        return f"No. {p.capitalize()} {row['cycle']} gets no security updates any more{' ' + said if said else ''}.{newest}", {"product": p, "cycle": row["cycle"], "eol": end, "supported": False}
    return f"Yes. {p.capitalize()} {row['cycle']} gets security updates" + (f" until {end}" if isinstance(end, str) else "") + f"; its last release is {row.get('latest', '?')}.{newest}", {"product": p, "cycle": row["cycle"], "eol": end, "supported": True}


@SKILLS.add("hephaestus_github", r"(?:show |check |what are |read )?my (?P<n>github notifications|github issues|github)(?: (?:today|now))?", r"(?:what's|is there anything|anything) new on (?:my )?(?P<n2>github)", r"(?:how is |look up |tell me about )?(?:the )?github (?:repo|repository|project) (?P<r>[\w.-]+/[\w.-]+)", r"(?:facts|stats|stars) (?:about|of|for) (?P<r2>[\w.-]+/[\w.-]+)(?: on github)?")
def github(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your GitHub notifications and issues, or facts about a project.

    Say, for example: "my github notifications".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``r`` is a project.

    Returns:
        tuple[str, dict]: What there is.

    Raises:
        ValueError: When the project doesn't exist or there is no token.
    """
    head = {"X-GitHub-Api-Version": "2022-11-28", "Accept": "application/vnd.github+json"}
    repo = m.get("r") or m.get("r2")
    if repo:
        d = hub.get("github", f"https://api.github.com/repos/{repo}", headers=head, ttl=1800)
        if not d:
            raise ValueError(f"There is no public project {repo}")
        rel = hub.get("github", f"https://api.github.com/repos/{repo}/releases/latest", headers=head, ttl=1800)
        return f"{d['full_name']}: {d.get('description') or 'no description'}. {plural(d['stargazers_count'], 'star')}, {plural(d['open_issues_count'], 'open issue')}, {d.get('language') or 'several languages'}, licence {(d.get('license') or {}).get('spdx_id') or 'not stated'}, last change {d['pushed_at'][:10]}" + (f", newest release {rel['tag_name']} of {rel['published_at'][:10]}" if rel else "") + (". It is archived: nobody works on it any more" if d.get("archived") else "") + f". {d['html_url']}", {"repo": d["full_name"], "stars": d["stargazers_count"]}
    if not hub.key("GITHUB_TOKEN"):
        raise ValueError("Your own notifications need a token. Say \"how do I get a key for GitHub\" for the steps")
    notes = hub.get("github", "https://api.github.com/notifications", {"per_page": 20}, headers=head, ttl=60) or []
    issues = hub.get("github", "https://api.github.com/issues", {"filter": "assigned", "state": "open", "per_page": 10}, headers=head, ttl=60) or []
    lines = [f"{plural(len(notes), 'unread notification')} on GitHub" + ("" if notes else ".") + (":" if notes else "")]
    lines += [f"- {n['repository']['full_name']}: {n['subject']['title']} ({n['reason'].replace('_', ' ')})" for n in notes[:8]]
    if issues:
        lines.append("Assigned to you:")
        lines += [f"- {i['title']} {i['html_url']}" for i in issues[:6]]
    return "\n".join(lines), {"notifications": len(notes), "issues": len(issues)}


@SKILLS.add("hephaestus_stack_overflow", r"(?:search |ask |check )?stack ?overflow(?: (?:for|about|how to))?:? (?P<q>.+)", r"what does stack ?overflow say about (?P<q2>.+)")
def stack_overflow(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best answered questions on Stack Overflow.

    Say, for example: "stack overflow merge two dataframes".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q`` is the question.

    Returns:
        tuple[str, dict]: Questions with the start of the best answer.

    Raises:
        ValueError: When there is none.
    """
    q = m.get("q") or m.get("q2") or ""
    if not q:
        raise ValueError("What should I look for? For example \"stack overflow merge two dataframes\"")
    d = hub.get("stackexchange", "https://api.stackexchange.com/2.3/search/advanced", {"order": "desc", "sort": "relevance", "q": q, "site": "stackoverflow", "accepted": "True", "pagesize": 4}, ttl=3600) or {}
    rows = [{"title": html.unescape(i["title"]), "url": i["link"], "score": i["score"], "answer": i.get("accepted_answer_id")} for i in d.get("items") or []]
    if not rows:
        raise ValueError("Stack Overflow has no answered question like that. Fewer words often find more")
    lines = [f"- {r['title']} ({plural(r['score'], 'vote')}) {r['url']}" for r in rows]
    if rows[0]["answer"]:
        try:
            a = (hub.get("stackexchange", f"https://api.stackexchange.com/2.3/answers/{rows[0]['answer']}", {"site": "stackoverflow", "filter": "withbody"}, ttl=3600) or {}).get("items") or []
        except ValueError:
            a = []
        code = re.findall(r"<pre[^>]*><code>(.*?)</code></pre>", a[0]["body"], re.S) if a else []
        if code:
            lines.insert(0, "From the accepted answer to the first one:\n" + html.unescape(code[0]).strip()[:700] + "\n")
    return "\n".join(lines), {"questions": rows}


@SKILLS.add("hephaestus_tech_news", r"(?:what(?:'s| is) (?:new |hot |on |trending )*on |show me |read me |check )?(?:the )?(?:hacker ?news|hn)(?: (?:top|front) ?(?:page|stories))?(?: (?:about|on) (?P<q>.+))?", r"(?:what's |any )?(?:new |latest )?tech(?:nology)? headlines")
def tech_news(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The front page of Hacker News, or its stories about a subject.

    Say, for example: "what's on hacker news".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q`` is a subject.

    Returns:
        tuple[str, dict]: The stories.

    Raises:
        ValueError: When there is none.
    """
    q = m.get("q")
    d = hub.get("hackernews", "https://hn.algolia.com/api/v1/search", {"tags": "story" if q else "front_page", "query": q, "hitsPerPage": 8}, ttl=600) or {}
    rows = [{"title": h["title"], "url": h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}", "points": h.get("points") or 0, "comments": h.get("num_comments") or 0} for h in d.get("hits") or [] if h.get("title")]
    if not rows:
        raise ValueError(f"Hacker News has nothing about {q}")
    if not q:
        rows.sort(key=lambda r: -r["points"])
    return "Hacker News" + (f" about {q}" if q else "") + ":\n" + "\n".join(f"- {r['title']} ({r['points']} points, {plural(r['comments'], 'comment')}) {r['url']}" for r in rows), {"stories": rows, "topics": listed([r["title"] for r in rows[:3]])}
