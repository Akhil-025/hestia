"""
modules/hephaestus/software_skills.py

Looks after code: a map of a repository, a review of its weak spots, known vulnerabilities in what it depends on, a list of
those parts (SBOM), and running a piece of Python shut away from your files.
"""
from __future__ import annotations

import ast
import json
import re
import urllib.request
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from core.local_files import new, pick
from core.skills import Skills, listed, plural

SKILLS = Skills("hephaestus")
_SKIP = {".git", "node_modules", "__pycache__", "venv", ".venv", "build", "dist", "site-packages", ".mypy_cache", ".ruff_cache", ".pytest_cache"}


def root(text: str) -> Path:
    """The project a sentence means.

    Args:
        text (str): The sentence.

    Returns:
        Path: Its folder; Hestia's own for "your code" and "hestia".

    Raises:
        ValueError: When it can't be found.
    """
    if re.search(r"\b(?:your(?:self| (?:own )?(?:code|repo|repository|dependencies))|hestia)\b", text, re.I):
        return Path.cwd()
    p = pick(text, (), folders=True)
    if p is None:
        raise ValueError("Which project? Give its folder, such as \"D:/code/gearbox\", or say \"your code\" for mine")
    return p


def sources(top: Path, ending: str = ".py") -> Iterator[Path]:
    """The source files of a project.

    Args:
        top (Path): Its folder.
        ending (str): The file ending, such as ``.py``. Defaults to ``'.py'``.

    Yields:
        Path: Each file.
    """
    n = 0
    for p in sorted(top.rglob(f"*{ending}")):
        if not _SKIP & set(p.relative_to(top).parts) and p.is_file() and p.stat().st_size < 3_000_000:
            n += 1
            if n > 5000:
                return
            yield p


def tree(p: Path) -> ast.Module | None:
    """A parsed file.

    Args:
        p (Path): The file.

    Returns:
        ast.Module | None: The tree; None when it isn't valid Python.
    """
    try:
        return ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, ValueError):
        return None


def circles(uses: dict[str, set[str]]) -> list[list[str]]:
    """Groups of files that need each other in a circle (Tarjan's strongly connected components).

    Args:
        uses (dict[str, set[str]]): Which file imports which.

    Returns:
        list[list[str]]: The groups with more than one file.
    """
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on: set[str] = set()
    out: list[list[str]] = []
    for start in uses:
        if start in index:
            continue
        work = [(start, iter(sorted(uses[start])))]
        index[start] = low[start] = len(index)
        stack.append(start)
        on.add(start)
        while work:
            v, it = work[-1]
            w = next((x for x in it if x in uses), None)
            if w is not None:
                if w not in index:
                    index[w] = low[w] = len(index)
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(sorted(uses[w]))))
                elif w in on:
                    low[v] = min(low[v], index[w])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                group = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    group.append(w)
                    if w == v:
                        break
                if len(group) > 1:
                    out.append(sorted(group))
    return out


@SKILLS.add("hephaestus_repo_map", r"(?:map|index|show (?:me )?the (?:structure|architecture|dependencies) of) (?:the |my )?(?:repo(?:sitory)?|project|codebase|code|your code)\b.*", r"(?:who|what) (?:calls|uses) (?:the )?(?:function|class|method) (?P<fn>\w+)(?: in .+)?", r"where is (?:the )?(?:function|class|method) (?P<fn2>\w+)(?: defined)?(?: in .+)?")
def repo_map(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a Python project consists of, what depends on what, or where a function is used.

    Say, for example: "map your code".

    Args:
        engine (Any): Hephaestus.
        text (str): The request with the folder.
        m (dict): ``fn``, a function to look for.

    Returns:
        tuple[str, dict]: What a Python project consists of, what depends on what, or where a
            function is used.
    """
    want = m.get("fn") or m.get("fn2")
    top = root(text if not want or re.search(r"\bin\b", text) else "your code")
    files = {p: tree(p) for p in sources(top)}
    if not files:
        raise ValueError("I found no Python files there")
    name = {p: ".".join(p.relative_to(top).with_suffix("").parts).removesuffix(".__init__") for p in files}
    if want:
        made, used = [], []
        for p, t in files.items():
            for n in ast.walk(t) if t else []:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == want:
                    made.append(f"{p.relative_to(top)}:{n.lineno}")
                elif isinstance(n, ast.Call) and (getattr(n.func, "id", None) == want or getattr(n.func, "attr", None) == want):
                    used.append(f"{p.relative_to(top)}:{n.lineno}")
        if not made and not used:
            raise ValueError(f"Nothing there is called {want}")
        return f"{want} is defined in {listed(made) or 'another package'} and called {plural(len(used), 'time')}" + (":\n" + "\n".join(f"- {u}" for u in used[:20]) if used else ". It may be unused, or called by name."), {"defined": made, "used": used}
    known, uses, outside = {v: v for v in name.values()}, defaultdict(set), Counter()
    funcs = classes = lines = 0
    big: list[tuple[int, str]] = []
    for p, t in files.items():
        me = name[p]
        uses[me] |= set()
        lines += p.read_bytes().count(b"\n")
        for n in ast.walk(t) if t else []:
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] + [f"{n.module}.{a.name}" for a in n.names] if isinstance(n, ast.ImportFrom) and not n.level else []
            for x in mods:
                if x in known and x != me:
                    uses[me].add(x)
            if mods and not any(x.split(".")[0] in {k.split(".")[0] for k in known} for x in mods):
                outside[mods[0].split(".")[0]] += 1
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs += 1
                big.append(((n.end_lineno or 0) - n.lineno, f"{n.name} in {p.relative_to(top)}"))
            classes += isinstance(n, ast.ClassDef)
    top_level = Counter(v.split(".")[0] for v in name.values())
    needed = Counter(x for v in uses.values() for x in v)
    loop = circles({k: v - {k} for k, v in uses.items()})
    broken = [str(p.relative_to(top)) for p, t in files.items() if t is None]
    said = (f"{top.name}: {plural(len(files), 'Python file')}, {lines:,} lines, {funcs:,} functions, {classes:,} classes.\nParts: {listed([f'{k} ({v})' for k, v in top_level.most_common(8)])}.\n"
            f"Most needed: {listed([f'{k} (by {v})' for k, v in needed.most_common(6)]) or 'nothing is shared'}.\nLongest functions: {listed([f'{n} ({k} lines)' for k, n in sorted(big, reverse=True)[:4]])}.\n"
            + (f"{plural(len(loop), 'circle')} of imports: {'; '.join(' and '.join(c[:4]) for c in loop[:3])}." if loop else "No circular imports.") + (f"\nNot valid Python: {listed(broken[:5])}." if broken else ""))
    return said, {"files": len(files), "uses": {k: sorted(v) for k, v in uses.items()}, "circles": loop, "outside": dict(outside.most_common(40))}


_KEYLIKE = re.compile(r"(?:password|passwd|secret|api_?key|token)$", re.I)


def review(p: Path, t: ast.Module) -> list[tuple[int, str, str]]:
    """Weak spots in one file.

    Args:
        p (Path): The file.
        t (ast.Module): Its tree.

    Returns:
        list[tuple[int, str, str]]: Line, weight (``high``, ``medium``, ``low``) and what it is.
    """
    out: list[tuple[int, str, str]] = []
    text = p.read_text(encoding="utf-8", errors="replace")
    within = {id(c) for n in ast.walk(t) if isinstance(n, (ast.With, ast.AsyncWith)) for i in n.items for c in ast.walk(i.context_expr)}
    names_used = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} | {n.value.id for n in ast.walk(t) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    literal = " ".join(n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, str))
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in [*n.args.defaults, *n.args.kw_defaults]:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)) or isinstance(d, ast.Call) and getattr(d.func, "id", "") in ("list", "dict", "set"):
                    out.append((n.lineno, "medium", f"{n.name} has a list or dictionary as default value, which all calls share"))
            size = (n.end_lineno or n.lineno) - n.lineno
            branches = sum(isinstance(x, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.BoolOp, ast.IfExp)) for x in ast.walk(n))
            if size > 150 or branches > 30:
                out.append((n.lineno, "low", f"{n.name} is hard to follow ({size} lines, {branches} branches)"))
        elif isinstance(n, ast.ExceptHandler):
            empty = len(n.body) == 1 and isinstance(n.body[0], ast.Pass)
            if n.type is None:
                out.append((n.lineno, "medium", "a bare except also catches Ctrl+C and the end of the program"))
            elif empty and getattr(n.type, "id", "") in ("Exception", "BaseException"):
                out.append((n.lineno, "medium", "every error is swallowed without a word"))
        elif isinstance(n, ast.Call):
            f = getattr(n.func, "id", None) or getattr(n.func, "attr", "")
            owner = getattr(getattr(n.func, "value", None), "id", "")
            kw = {k.arg: k.value for k in n.keywords}
            if f in ("eval", "exec") and not owner and n.args and not isinstance(n.args[0], ast.Constant):
                out.append((n.lineno, "high", f"{f} runs text as code"))
            if owner in ("pickle", "marshal") and f in ("load", "loads"):
                out.append((n.lineno, "medium", f"{owner}.{f} runs code from the data it reads; only use it on files you made"))
            if owner == "yaml" and f == "load" and "Loader" not in kw and len(n.args) < 2:
                out.append((n.lineno, "high", "yaml.load without a safe loader can run code"))
            if isinstance(kw.get("shell"), ast.Constant) and kw["shell"].value is True and n.args and not isinstance(n.args[0], ast.Constant):
                out.append((n.lineno, "high", "a command line is put together from parts and given to the shell"))
            if owner == "requests" and f in ("get", "post", "put", "delete", "patch", "request") and "timeout" not in kw:
                out.append((n.lineno, "medium", f"requests.{f} without a timeout can wait forever"))
            if isinstance(kw.get("verify"), ast.Constant) and kw["verify"].value is False:
                out.append((n.lineno, "high", "the check of the server's certificate is switched off"))
            if f == "open" and not owner and id(n) not in within:
                out.append((n.lineno, "low", "a file is opened without \"with\", so it may stay open"))
            if f in ("execute", "executemany") and n.args and (isinstance(n.args[0], ast.JoinedStr) and any(isinstance(v, ast.FormattedValue) for v in n.args[0].values) or isinstance(n.args[0], ast.BinOp) and isinstance(n.args[0].op, (ast.Mod, ast.Add)) and not isinstance(n.args[0].right, ast.Constant)):
                out.append((n.lineno, "medium", "an SQL statement is put together from text; make sure that no outside value gets in, or use ? placeholders"))
            if owner == "hashlib" and f in ("md5", "sha1") and "usedforsecurity" not in kw and re.search(r"password", literal, re.I):
                out.append((n.lineno, "medium", f"{f} is too weak to protect passwords"))
        elif isinstance(n, ast.Compare):
            for op, c in zip(n.ops, n.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(c, ast.Constant) and c.value is None:
                    out.append((n.lineno, "low", "compare with None using \"is\""))
                if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(c, ast.Constant) and isinstance(c.value, (int, str)) and not isinstance(c.value, bool):
                    out.append((n.lineno, "medium", "\"is\" compares identity, not value"))
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) and len(n.value.value) >= 8 and any(_KEYLIKE.search(getattr(x, "id", "") or getattr(x, "attr", "")) for x in n.targets) and not re.search(r"[ ${}<>]|your|example|change|xxx|\.\.\.", n.value.value, re.I):
            out.append((n.lineno, "high", "a password or key is written in the code"))
        elif isinstance(n, ast.Assert) and isinstance(n.test, ast.Tuple) and n.test.elts:
            out.append((n.lineno, "high", "this assert is always true, because it checks a tuple"))
        elif isinstance(n, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            pass
        for body in (getattr(n, "body", None), getattr(n, "orelse", None), getattr(n, "finalbody", None)):
            if isinstance(body, list):
                for a, b in zip(body, body[1:]):
                    if isinstance(a, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                        out.append((b.lineno, "medium", "this can never be reached"))
                        break
    if p.name != "__init__.py" and "__all__" not in text:
        for n in t.body:
            for a in n.names if isinstance(n, (ast.Import, ast.ImportFrom)) and getattr(n, "module", "") != "__future__" else []:
                nm = (a.asname or a.name).split(".")[0]
                if nm != "*" and nm not in names_used and not re.search(rf"\b{re.escape(nm)}\b", literal) and "noqa" not in text.splitlines()[n.lineno - 1]:
                    out.append((n.lineno, "low", f"{nm} is imported but not used"))
    return sorted(set(out))


@SKILLS.add("hephaestus_code_review", r"(?:audit|check) (?:the |my )?(?:code|project|repo(?:sitory)?|script|your code)\b.*", r"review your (?:own )?code", r"(?:do |make )?(?:a )?code review (?:of|for) .+", r"(?:find|look for) (?:bugs|problems|weak spots) in .+(?:\.py\b|code|project|repo).*")
def code_review(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Bugs, risky constructs and hard-to-read places in Python code.

    Say, for example: "review your code".

    Args:
        engine (Any): Hephaestus.
        text (str): The request with a file or folder.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The findings, most serious first.
    """
    one = pick(text, (".py",))
    top = one.parent if one else root(text)
    found: list[tuple[int, str, int, str]] = []
    broken = []
    files = [one] if one else [p for p in sources(top) if "tests" not in p.relative_to(top).parts]
    for p in files:
        t = tree(p)
        if t is None:
            broken.append(str(p.relative_to(top)))
            continue
        found += [({"high": 0, "medium": 1, "low": 2}[w], str(p.relative_to(top)), n, s) for n, w, s in review(p, t)]
    found.sort()
    count = Counter(f[0] for f in found)
    if not found and not broken:
        return f"I found nothing in {plural(len(files), 'file')}. This finds known patterns, not mistakes in the logic; tests do that.", {"findings": []}
    kinds = Counter((f[0], re.sub(r"\b\w+ (?=is hard|has a list|is imported)", "", f[3])) for f in found)
    lines = [f"- {'serious' if w == 0 else 'worth fixing' if w == 1 else 'tidy up'}: {file} line {n}: {s}" for w, file, n, s in found[:18]]
    return f"{plural(len(files), 'file')}: {count[0]} serious, {count[1]} worth fixing, {count[2]} to tidy up." + (f" Not valid Python: {listed(broken[:5])}." if broken else "") + "\n" + "\n".join(lines) + (f"\n... and {len(found) - 18} more; most common: {listed([f'{k[1]} ({v})' for k, v in kinds.most_common(3)])}." if len(found) > 18 else ""), {"findings": [{"file": f, "line": n, "weight": w, "what": s} for w, f, n, s in found]}


def parts(top: Path) -> list[dict]:
    """What a project depends on, with versions where they are known.

    Args:
        top (Path): Its folder.

    Returns:
        list[dict]: ``name``, ``version``, ``eco`` (PyPI or npm) and ``pinned``.
    """
    from importlib import metadata
    out: dict[tuple[str, str], dict] = {}
    own = (top / "main.py").exists() and (top / "core/platform.py").exists()
    for f in [*top.glob("requirements*.txt"), *top.glob("*lock*.txt")]:
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*([A-Za-z0-9][\w.-]*)(?:\[[^\]]*\])?\s*(?:==\s*([\w.+!-]+))?", line.split("#")[0])
            if m and m[1]:
                n = re.sub(r"[-_.]+", "-", m[1]).lower()
                v = m[2] or ""
                if not v and own:                                    # Hestia's own surroundings say what is really installed
                    try:
                        v = metadata.version(m[1])
                    except metadata.PackageNotFoundError:
                        pass
                have = out.get(("PyPI", n))
                if have is None or v and not have["version"]:
                    out[("PyPI", n)] = {"name": n, "version": v, "eco": "PyPI", "pinned": bool(m[2])}
    if (top / "pyproject.toml").exists():
        try:
            import tomllib
            doc = tomllib.loads((top / "pyproject.toml").read_text(encoding="utf-8"))
        except (ImportError, ValueError):
            doc = {}
        for d in (doc.get("project") or {}).get("dependencies") or []:
            m = re.match(r"([\w.-]+)(?:\[[^\]]*\])?\s*(?:==\s*([\w.]+))?", d)
            if m:
                n = re.sub(r"[-_.]+", "-", m[1]).lower()
                out.setdefault(("PyPI", n), {"name": n, "version": m[2] or "", "eco": "PyPI", "pinned": bool(m[2])})
    if (top / "package-lock.json").exists():
        for k, v in (json.loads((top / "package-lock.json").read_text(encoding="utf-8")).get("packages") or {}).items():
            if k and v.get("version"):
                n = k.split("node_modules/")[-1]
                out[("npm", f"{n}@{v['version']}")] = {"name": n, "version": v["version"], "eco": "npm", "pinned": True}
    return sorted(out.values(), key=lambda r: (r["eco"], r["name"]))


def advisories(rows: list[dict], opener: Any = None) -> dict[str, list[dict]]:
    """Known vulnerabilities, from the open database osv.dev. Only package names and versions are sent.

    Args:
        rows (list[dict]): From ``parts``.
        opener (Any): Sends a request; the standard library's when omitted.

    Returns:
        dict[str, list[dict]]: Package to ``id``, ``what``, ``severity`` and ``fixed``.

    Raises:
        ValueError: When it can't be reached.
    """
    go = opener or urllib.request.urlopen

    def ask(url: str, body: Any = None) -> dict:
        """One request.

        Args:
            url (str): The address.
            body (Any): Sent as JSON when given.

        Returns:
            dict: The answer.

        Raises:
            ValueError: When it fails.
        """
        try:
            with go(urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"}), timeout=30) as r:
                return json.loads(r.read().decode())
        except (OSError, ValueError) as exc:
            raise ValueError(f"The vulnerability database (osv.dev) can't be reached ({type(exc).__name__})") from exc
    known = [r for r in rows if r["version"]]
    out: dict[str, list[dict]] = {}
    for i in range(0, len(known), 500):
        got = ask("https://api.osv.dev/v1/querybatch", {"queries": [{"package": {"name": r["name"], "ecosystem": r["eco"]}, "version": r["version"]} for r in known[i:i + 500]]})
        for r, g in zip(known[i:i + 500], got.get("results") or []):
            for v in (g or {}).get("vulns") or []:
                out.setdefault(f"{r['name']} {r['version']}", []).append({"id": v["id"]})
    n = 0
    for k, vs in out.items():
        for v in vs:
            n += 1
            if n > 60:
                break
            d = ask(f"https://api.osv.dev/v1/vulns/{v['id']}")
            v["what"] = str(d.get("summary") or d.get("details") or "")[:140].replace("\n", " ")
            v["severity"] = str((d.get("database_specific") or {}).get("severity") or "").lower()
            v["aliases"] = d.get("aliases") or []
            v["fixed"] = sorted({e["fixed"] for a in d.get("affected") or [] if (a.get("package") or {}).get("name", "").lower() == k.split()[0] for r in a.get("ranges") or [] if r.get("type") != "GIT" for e in r.get("events") or [] if e.get("fixed")})[-1:]
    for k, vs in out.items():                                                  # the same hole is listed by several databases
        seen: set[str] = set()
        keep = []
        for v in vs:
            ids = {v["id"], *v.get("aliases", [])}
            if not ids & seen:
                keep.append(v)
            seen |= ids
        out[k] = keep
    return out


@SKILLS.add("hephaestus_dependency_check", r"(?:check|scan|audit) (?:the |my |your )?(?:(?:project|repo\w*|code)(?:'s)? )?(?:dependencies|packages|requirements)\b.*", r"(?:are|is) (?:any of )?(?:the |my |your )?(?:dependencies|packages) (?:vulnerable|safe|out of date|secure)\b.*", r"(?:any )?(?:known )?vulnerabilities in .+")
def dependency_check(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Known vulnerabilities in the packages a project uses.

    Say, for example: "check your dependencies".

    Args:
        engine (Any): Hephaestus.
        text (str): The request with a folder, or "your dependencies".
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The vulnerable packages and the version that repairs them.
    """
    rows = parts(root(text))
    if not rows:
        raise ValueError("I found no requirements.txt, pyproject.toml or package-lock.json there")
    bad, blind = advisories(rows), [r["name"] for r in rows if not r["version"]]
    lines = []
    for k, vs in sorted(bad.items(), key=lambda x: -len(x[1])):
        worst = next((s for s in ("critical", "high", "moderate", "medium", "low") if any(v.get("severity") == s for v in vs)), "")
        fixed = sorted({f for v in vs for f in v.get("fixed") or []}, key=lambda x: [int(n) if n.isdigit() else 0 for n in re.split(r"\D+", x)])
        lines.append(f"- {k}: {plural(len(vs), 'known hole')}{f' (worst: {worst})' if worst else ''}. {vs[0].get('what', '')}" + (f" Fixed in {fixed[-1]}." if fixed else " No fixed version is listed."))
    return (f"{plural(len(bad), 'package')} of {len(rows)} {'has' if len(bad) == 1 else 'have'} known vulnerabilities:\n" + "\n".join(lines[:15]) if bad else f"No known vulnerabilities in {plural(len(rows) - len(blind), 'package')}.") + (f"\nI couldn't check {plural(len(blind), 'package')} without a fixed version: {listed(blind[:6])}{'...' if len(blind) > 6 else ''}." if blind else ""), {"vulnerable": bad, "unknown": blind}


@SKILLS.add("hephaestus_sbom", r"(?:make|create|generate|write|export) (?:an? |the )?(?:sbom|software bill of materials)\b.*")
def sbom(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A list of a project's parts in the CycloneDX format.

    Say, for example: "make an sbom for hestia".

    Args:
        engine (Any): Hephaestus.
        text (str): The request with a folder; Hestia's own without one.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The file.
    """
    top = root(text if re.search(r"\b(?:for|of)\b(?! (?:hestia|materials$))", text) and pick(text, (), folders=True) else "your code")
    rows = parts(top)
    if not rows:
        raise ValueError("I found no list of dependencies there")
    comps = [{"type": "library", "name": r["name"], **({"version": r["version"]} if r["version"] else {}), "bom-ref": f"{r['name']}@{r['version'] or 'unknown'}", "purl": f"pkg:{'pypi' if r['eco'] == 'PyPI' else 'npm'}/{r['name'].replace('@', '%40')}" + (f"@{r['version']}" if r["version"] else "")} for r in rows]
    doc = {"bomFormat": "CycloneDX", "specVersion": "1.5", "serialNumber": f"urn:uuid:{uuid.uuid4()}", "version": 1, "metadata": {"timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "component": {"type": "application", "name": top.name, "bom-ref": top.name}, "tools": [{"vendor": "Hestia", "name": "hephaestus"}]}, "components": comps}
    p = new("hephaestus", f"{top.name}-sbom.cdx.json")
    p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    loose = sum(not r["pinned"] for r in rows)
    return f"{plural(len(rows), 'part')} listed in {p}." + (f" {loose} have no fixed version in the project's files, so another installation may differ." if loose else ""), {"file": str(p), "parts": len(rows)}


@SKILLS.add("hephaestus_run_code", r"(?:run|execute|test) (?:this|the following) (?:python )?(?:code|script|program)(?: (?:in (?:the|a) sandbox|safely))?\s*:?\s*(?P<code>.+)", r"(?:run|execute) (?P<file>.*\.py)\b (?:in (?:the|a) sandbox|safely)")
def run_code(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Run Python shut away from your files and the network.

    Say, for example: "run this code in the sandbox: print(2**10)".

    Args:
        engine (Any): Hephaestus.
        text (str): The request; line breaks are kept.
        m (dict): ``code`` or ``file``.

    Returns:
        tuple[str, dict]: The output and any files it made.
    """
    from core import sandbox
    if m.get("file"):
        p = pick(m["file"], (".py",))
        if p is None:
            raise ValueError("I can't find that script")
        code = p.read_text(encoding="utf-8")
    else:
        i = re.search(r"(?:code|script|program)(?: (?:in (?:the|a) sandbox|safely))?\s*:?\s*", text, re.I)
        code = re.sub(r"^```(?:python)?\s*|\s*```$", "", text[i.end():].strip() if i else m.get("code", ""))
    r = sandbox.run(code, allow_weak=bool(getattr(engine, "_sandbox_weak", False)))
    files = []
    for n, data in r.files.items():
        p = new("hephaestus", n)
        p.write_bytes(data)
        files.append(str(p))
    if not r.ok and not r.out:
        raise ValueError(f"It didn't run through: {r.err.strip()[-600:]}")
    return (r.out.strip()[:3000] or "It ran and printed nothing.") + (f"\nThen it stopped with: {r.err.strip()[-400:]}" if not r.ok else "") + (f"\nIt made {listed(files)}." if files else ""), {"ok": r.ok, "level": r.level, "files": files}
