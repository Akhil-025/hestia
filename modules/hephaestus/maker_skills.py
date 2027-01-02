"""
modules/hephaestus/maker_skills.py

Two jobs for the workshop. Small tools of your own: a list of checks first, your OK, then the simplest program that passes them all,
tried out in the sandbox. And figures: what moved in a table since last week, and which explanations hold up against the data.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

from core import sandbox
from core.book import book
from core.local_files import need, new
from core.skills import Skills, listed, plural
from core.think import must

SKILLS = Skills("hephaestus")
_TRIES = 3                                                         # how often one check may fail before the work stops
_FORBIDDEN = {"subprocess", "socket", "requests", "urllib", "http", "ctypes", "shutil", "ftplib", "smtplib", "multiprocessing", "webbrowser"}


# ------------------------------------------------------------------ tools of your own
def _program(code: str, checks: list[dict]) -> str:
    """The program that tries a tool with every check.

    Args:
        code (str): The tool, with a function ``run(text)``.
        checks (list[dict]): ``input`` of each.

    Returns:
        str: Python that prints one JSON line with what came out of each.
    """
    return ("import json, traceback\n_ns = {'__name__': 'tool'}\n_out = []\n"
            f"try:\n    exec(compile({code!r}, 'tool.py', 'exec'), _ns)\n    _bad = ''\nexcept Exception:\n    _bad = traceback.format_exc()[-600:]\n"
            f"for _i in json.loads({json.dumps([c['input'] for c in checks])!r}):\n"
            "    try:\n        _out.append({'out': str(_ns['run'](_i))[:3000], 'err': ''} if not _bad else {'out': '', 'err': _bad})\n"
            "    except Exception:\n        _out.append({'out': '', 'err': traceback.format_exc()[-600:]})\nprint('\\n@@' + json.dumps(_out))\n")


def passes(check: dict, out: str, err: str) -> bool:
    """Whether a check is met.

    Args:
        check (dict): ``kind`` (``contains``, ``equals``, ``number`` or ``message``) and ``expect``.
        out (str): What the tool gave.
        err (str): Its error, if it broke.

    Returns:
        bool: True if so.
    """
    if err:
        return False
    want, got = str(check.get("expect") or "").strip(), out.strip()
    if check["kind"] == "equals":
        return got.lower() == want.lower()
    if check["kind"] == "number":
        a = re.search(r"-?\d[\d,]*(?:\.\d+)?", want)
        return bool(a) and any(abs(float(x.replace(",", "")) - float(a[0].replace(",", ""))) <= max(0.01, 0.005 * abs(float(a[0].replace(",", "")))) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", got))            # type: ignore[index]
    if check["kind"] == "message":                                 # with bad input: a sentence for a person, not an error of the program
        return bool(got) and len(got) < 400 and "Traceback" not in got and got.lower() not in ("none", "nan", "inf")
    return want.lower() in got.lower()


def problem_in(code: str) -> str:
    """What speaks against running a piece of code.

    Args:
        code (str): The program.

    Returns:
        str: A sentence, or "".
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"line {exc.lineno} isn't valid Python: {exc.msg}"
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    if used & _FORBIDDEN:
        return f"it wants {listed(sorted(used & _FORBIDDEN))}, and a tool may not reach the network or start other programs"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" and n.args.args for n in tree.body):
        return "it has no function run(text)"
    return ""


def tried(code: str, checks: list[dict], weak: bool = False) -> list[dict]:
    """Run a tool with every check, away from your files.

    Args:
        code (str): The tool.
        checks (list[dict]): The checks.
        weak (bool): Whether it may run where it can't be shut in properly. Defaults to ``False``.

    Returns:
        list[dict]: ``ok``, ``out`` and ``err`` for each check.

    Raises:
        ValueError: When this computer can't shut a program in.
    """
    r = sandbox.run(_program(code, checks), seconds=20, allow_weak=weak)
    if "@@" not in r.out:
        if "can't shut a program in" in r.err:
            raise ValueError(r.err)
        return [{"ok": False, "out": "", "err": (r.err or "it stopped without an answer")[-400:]} for _ in checks]
    rows = json.loads(r.out.rpartition("@@")[2].splitlines()[0])
    return [{"ok": passes(c, x["out"], x["err"]), **x} for c, x in zip(checks, rows)]


def _weak(he: Any) -> bool:
    """Whether the config allows programs that can only be put in a folder.

    Args:
        he (Any): Hephaestus.

    Returns:
        bool: ``sandbox.allow_weak``.
    """
    return bool(getattr(he, "_sandbox_weak", False))


def _mark(checks: list[dict]) -> str:
    """A seal on the checks, so that nobody can soften them later.

    Args:
        checks (list[dict]): The checks.

    Returns:
        str: Their fingerprint.
    """
    return hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest()


@SKILLS.add("hephaestus_maker_plan", r"(?:build|make|write)(?: me)? (?:a |an )?(?:small |tiny |little )*(?:tested|checked) tool\s*(?:that|which|to|for|:)\s*(?P<q>.+)")
def tool_plan(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """The checks that would prove a small tool works, for you to approve before anything is built.

    Say, for example: "build a tested tool that works out km per litre from distance and fuel".

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q``, what it should do.

    Returns:
        tuple[str, dict]: Questions if something important is open, and the checks.
    """
    q = (m.get("q") or text).strip()
    d = must(f"Somebody needs a small tool that does this: {q}\nIt gets one line of text and answers with text. Don't build it yet. "
             "Give a short name (one or two words), up to five questions, only about things that would change the result, one sentence on how to use it, and 3 to 6 checks with inputs a real person would type and the exact right result, worked out by you.\n"
             'kind is "number" (the result holds this number), "contains" (it holds these words) or "equals".\nForm: {"name": "...", "questions": ["..."], "use": "...", "checks": [{"what": "...", "input": "...", "kind": "number", "expect": "..."}]}',
             lambda x: x["name"] and len(x["checks"]) >= 2 and all(str(c["input"]).strip() and str(c["expect"]).strip() for c in x["checks"]), "Planning a tool", mine=False)
    checks = [{"what": str(c.get("what") or "gives the right result"), "input": str(c["input"]), "kind": c["kind"] if c.get("kind") in ("number", "contains", "equals") else "contains", "expect": str(c["expect"])} for c in d["checks"][:6]]
    checks += [{"what": "with nothing typed in, it says what it needs", "input": "", "kind": "message", "expect": ""}, {"what": "with nonsense, it says so in a sentence", "input": "blah ??? --", "kind": "message", "expect": ""}, {"what": "a very long input doesn't break it", "input": "9" * 3000, "kind": "message", "expect": ""}]
    name = re.sub(r"[^a-z0-9 ]", "", str(d["name"]).lower()).strip()[:30] or "tool"
    book("hephaestus").put("tool", name, does=q, use=str(d.get("use") or ""), checks=checks, seal=_mark(checks), code="", state="planned")
    lines = [f"\"{name}\" would prove itself with these checks:"] + [f"{i}. {c['what']}" + (f": \"{c['input']}\" gives {c['expect']}" if c["expect"] else "") for i, c in enumerate(checks, 1)]
    ask = [str(x) for x in (d.get("questions") or []) if str(x).strip()][:5]
    if ask:
        lines += ["Before I build it:"] + [f"- {x}" for x in ask] + ["If an answer changes a check, ask for the tool again with it."]
    lines.append(f"Look at the results above; I worked them out, so they can be wrong. If they are right, say \"build the tool {name}\". On a phone you use it by asking me: \"use the tool {name}: ...\".")
    return "\n".join(lines), {"name": name, "checks": checks, "questions": ask}


@SKILLS.add("hephaestus_maker_build", r"(?:build|go ahead with|try again with) the tool (?P<n>[\w -]+)")
def tool_build(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Build a planned tool, run every check, repair what fails and run all of them again; the checks stay as you approved them.

    Say, for example: "build the tool mileage".

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``n``, the tool.

    Returns:
        tuple[str, dict]: How the checks went, and the file.

    Raises:
        ValueError: When it isn't planned, or its checks were changed.
    """
    b = book("hephaestus")
    t = b.one("tool", m.get("n") or "")
    if t is None:
        raise ValueError(f"No tool called {m.get('n')} is planned. Say \"build a tested tool that ...\" first")
    checks = t["checks"]
    if _mark(checks) != t["seal"]:
        raise ValueError("The checks of this tool aren't the ones you approved. Ask for the tool again")
    want = (f"Write a small Python tool. It does this: {t['does']}\nIt has a function run(text: str) -> str that gets what a person typed and returns a short answer in plain words. Python's own library only: no network, no files, no other programs, no input(). "
            "With empty or unusable input it returns one friendly sentence with an example. Keep it as simple as possible, with a comment on every step that isn't obvious.\nIt has to pass:\n"
            + "\n".join(f"- run({c['input'][:80]!r}) " + (f"must {'be' if c['kind'] == 'equals' else 'contain'} {c['expect']!r}" if c["expect"] else "returns a helpful sentence, no error") for c in checks))
    form, code, failed, says = '\nForm: {"code": "the whole program"}', "", {i: 0 for i in range(len(checks))}, ""
    results: list[dict] = []
    for _ in range(_TRIES * 2):
        d = must(want + says + form, lambda x: "def run" in str(x["code"]), "Building a tool", mine=False, most=3500)
        code = re.sub(r"^```(?:python)?\s*|\s*```$", "", str(d["code"]).strip())
        wrong = problem_in(code)
        results = [{"ok": False, "out": "", "err": wrong} for _ in checks] if wrong else tried(code, checks, _weak(he))
        bad = [i for i, r in enumerate(results) if not r["ok"]]
        if not bad:
            break
        for i in bad:
            failed[i] += 1
        if max(failed.values()) >= _TRIES:
            break
        says = f"\nYour last version:\n{code}\nThese checks failed; repair the program, not the checks:\n" + "\n".join(f"- {checks[i]['what']}: run({checks[i]['input'][:80]!r}) gave {(results[i]['err'] or results[i]['out'])[-300:]!r}" + (f", expected {checks[i]['expect']!r}" if checks[i]["expect"] else "") for i in bad[:4])
    bad = [i for i, r in enumerate(results) if not r["ok"]]
    if bad:
        b.change(t["id"], state="stuck", code=code)
        i = max(bad, key=lambda k: failed[k])
        return (f"I stopped: {plural(len(bad), 'check')} of {len(checks)} still {'fails' if len(bad) == 1 else 'fail'}. The one that failed {failed[i]} times: {checks[i]['what']}. With \"{checks[i]['input'][:80]}\" it gave \"{(results[i]['out'] or results[i]['err'])[-160:].strip()}\""
                + (f" and not {checks[i]['expect']}" if checks[i]["expect"] else "") + ". Either the check is wrong, or the description leaves something open. I didn't change any check."), {"passed": len(checks) - len(bad), "of": len(checks), "status": "failed"}
    out = new("hephaestus", f"{t['name']}.py")
    out.write_text(f'"""{t["name"]}: {t["does"]}\n\nUse it on a computer: python "{out.name}" "your text"\n"""\n' + code + '\n\nif __name__ == "__main__":\n    import sys\n    print(run(" ".join(sys.argv[1:])))\n', encoding="utf-8")
    b.change(t["id"], state="ready", code=code, file=str(out))
    return f"\"{t['name']}\" passes all {len(checks)} checks. Try it: \"use the tool {t['name']}: {checks[0]['input']}\" gives \"{results[0]['out'].strip()[:200]}\". The program is in {out}.", {"passed": len(checks), "of": len(checks), "file": str(out)}


@SKILLS.add("hephaestus_maker_use", r"(?:use|run|ask) (?:the |my )?tool (?P<n>[\w -]+?)\s*(?::|\bwith\b)\s*(?P<q>.+)", r"(?:show|list|which)(?: me)? (?:my |the )?(?:own |tested )?tools (?P<all>(?:i|you) (?:have )?(?:made|built)|of mine)")
def tool_use(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Use one of your own tools, also from the phone, or list them.

    Say, for example: "use the tool mileage: 300 km and 20 litres".

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``n`` and ``q``, what it gets.

    Returns:
        tuple[str, dict]: The tool's answer.

    Raises:
        ValueError: When there is no such tool, or it broke.
    """
    b = book("hephaestus")
    if not m.get("n"):
        rows = b.all("tool")
        if not rows:
            raise ValueError("You have no tools yet. Say \"build a tested tool that ...\"")
        return "\n".join(f"- {r['name']} ({r['state']}): {r['does'][:100]}" for r in rows), {"tools": [r["name"] for r in rows]}
    t = b.one("tool", m["n"])
    if t is None or t["state"] != "ready":
        raise ValueError(f"The tool {m['n']} isn't ready" if t else f"There is no tool called {m['n']}")
    r = tried(t["code"], [{"input": m["q"], "kind": "contains", "expect": ""}], _weak(he))[0]
    if r["err"]:
        raise ValueError(f"The tool broke on that input: {r['err'].strip().splitlines()[-1][:200]}")
    return r["out"].strip() or "It gave no answer.", {"tool": t["name"]}


# ------------------------------------------------------------------ what moved
def table(path: Path) -> Any:
    """A table with its dates found.

    Args:
        path (Path): A .csv, .tsv or .xlsx file.

    Returns:
        Any: A pandas DataFrame with a column ``_day``; the count of rows without a date is in ``attrs["undated"]``.

    Raises:
        ValueError: When no column holds dates.
    """
    import warnings

    import pandas as pd
    d = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else None, engine="python")
    d.columns = [str(c).strip() for c in d.columns]
    for c in sorted(d.columns, key=lambda c: not re.search(r"date|day|time|created|order(?:ed)? on", c, re.I)):
        if pd.api.types.is_numeric_dtype(d[c]):
            continue
        s = d[c].astype(str)
        iso = s.str.match(r"\s*\d{4}-\d").mean() > 0.5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = pd.to_datetime(d[c], errors="coerce", dayfirst=not iso, format="mixed")
        if t.notna().mean() > 0.7:
            d["_day"] = t.dt.tz_localize(None).dt.normalize() if getattr(t.dt, "tz", None) is None else t.dt.tz_convert(None).dt.normalize()
            out = d[d["_day"].notna()].drop(columns=[c])
            out.attrs["undated"] = int(t.isna().sum())
            return out
    raise ValueError(f"I see no column with dates in {path.name}")


def quality(d: Any, value: str) -> dict:
    """What is wrong with the rows before anything is concluded.

    Args:
        d (Any): From ``table``.
        value (str): The column of figures.

    Returns:
        dict: ``undated``, ``empty``, ``doubles``, ``odd`` (values far outside the rest) and ``gaps`` (days without a row though most have one).
    """
    v = d[value].dropna()
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    wide = 6 * (q3 - q1) if q3 > q1 else 6 * v.std() if len(v) > 1 else 0
    days = d["_day"].drop_duplicates()
    span = (days.max() - days.min()).days + 1
    gaps = span - len(days) if len(days) > 0.6 * span else 0
    return {"undated": d.attrs.get("undated", 0), "empty": int(d[value].isna().sum()), "doubles": int(d.duplicated().sum()), "odd": int(((v > q3 + wide) | (v < q1 - wide)).sum()) if wide else 0, "gaps": int(gaps)}


def _shown(x: float) -> str:
    """A figure in few digits.

    Args:
        x (float): The figure.

    Returns:
        str: With thousands separated.
    """
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.3g}"


@SKILLS.add("hephaestus_what_moved", r"what (?:moved|changed|happened) in (?:my |the )?(?:numbers|figures|data|sales|orders|traffic)?\s*(?:in |of |from )?(?P<f>.+\.(?:csv|tsv|xlsx)[\"”']?)(?:,? (?:for|look at|column) (?P<c>.+))?", r"why did (?:my |the )?(?P<c2>[\w ]+?) (?:drop|fall|rise|jump|go (?:up|down)|change) in (?P<f2>.+\.(?:csv|tsv|xlsx)[\"”']?)")
def what_moved(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """The change that matters most in the latest full week, every explanation the data can test, and which of them hold.

    Say, for example: "what moved in sales.csv".

    Args:
        he (Any): Hephaestus.
        text (str): The request with the file's name.
        m (dict): ``f`` and ``c``, a column.

    Returns:
        tuple[str, dict]: The quality of the data, the change, the explanations and a chart.

    Raises:
        ValueError: With fewer than three full weeks, or without a column of figures.
    """
    import pandas as pd
    p = need(m.get("f") or m.get("f2") or text, (".csv", ".tsv", ".xlsx"), "table")
    d = table(p)
    for c in d.columns:
        if c != "_day" and not pd.api.types.is_numeric_dtype(d[c]):
            x = pd.to_numeric(d[c].astype(str).str.replace(r"[₹$€£,\s]", "", regex=True), errors="coerce")
            if x.notna().mean() > 0.8:
                d[c] = x
    figures = [c for c in d.columns if c != "_day" and pd.api.types.is_numeric_dtype(d[c]) and not re.search(r"\bid\b|_id$|^id|phone|\bpin|zip|year|month|code|number$|^no\.?$", c, re.I)]
    if not figures:
        raise ValueError(f"I see no column with figures in {p.name}")
    named = (m.get("c") or m.get("c2") or "").strip().lower()
    pickd = next((c for c in figures if named and (named in c.lower() or c.lower() in named)), None)
    # Weeks end on the last day in the data, so the latest week is always a full one.
    end = d["_day"].max()
    d["_week"] = ((end - d["_day"]).dt.days // 7).astype(int)
    full = ((end - d["_day"].min()).days + 1) // 7
    if full < 3:
        raise ValueError(f"{p.name} covers {plural(full, 'full week')}. I need at least three to tell a change from the usual ups and downs")
    use = d[d["_week"] < full]

    def weekly(frame: Any, c: str) -> Any:
        """Sums by week, the oldest first.

        Args:
            frame (Any): The rows.
            c (str): The column.

        Returns:
            Any: A pandas Series over week numbers; 0 is the latest.
        """
        return frame.groupby("_week")[c].sum().reindex(range(full - 1, -1, -1), fill_value=0.0)

    def size(c: str) -> float:
        """How unusual the last week is against the ones before.

        Args:
            c (str): The column.

        Returns:
            float: The distance from their mean, in their own spread.
        """
        w = weekly(use, c)
        past = w.iloc[:-1].iloc[-8:]
        return abs(w.iloc[-1] - past.mean()) / max(float(past.std() or 0), 0.02 * abs(past.mean()), 1e-9)
    col = pickd or max(figures, key=size)
    q, w = quality(d, col), weekly(use, col)
    now, before, usual = float(w.iloc[-1]), float(w.iloc[-2]), float(w.iloc[:-1].iloc[-8:].mean())
    year = float(w.iloc[-53]) if full >= 53 else None
    diff, base = now - before, before
    a, z = use[use["_week"] == 0], use[use["_week"] == 1]
    pct = lambda x, y: f"{(x - y) / abs(y):+.0%}" if y else "from zero"          # noqa: E731
    span = lambda k: f"{(end - timedelta(days=7 * k + 6)):%d %b} to {(end - timedelta(days=7 * k)):%d %b}"          # noqa: E731
    lines = ["The data first: " + (listed([t for n, t in ((q["undated"], plural(q["undated"], "row") + " without a date (left out)"), (q["empty"], plural(q["empty"], "row") + f" without {col}"), (q["doubles"], plural(q["doubles"], "row") + " that are exact copies"), (q["odd"], plural(q["odd"], "value") + " far outside the rest"), (q["gaps"], plural(q["gaps"], "day") + " without any row")) if n]) or "no missing dates, copies or strange values") + "."]
    lines.append(f"{col}, {span(0)}: {_shown(now)}, against {_shown(before)} the week before ({pct(now, before)}), {_shown(usual)} on average over the {min(8, full - 1)} weeks before ({pct(now, usual)})" + (f", and {_shown(year)} in the same week last year ({pct(now, year)})" if year is not None else "") + f". Formula: sum of {col} over the seven days.")
    noise = float(w.iloc[:-1].iloc[-8:].std() or 0)
    ordinary = abs(now - usual) <= 1.5 * noise and abs(diff) <= 2 * noise
    if ordinary:
        lines.append(f"That is within the usual ups and downs (about ±{_shown(noise)}), so it may need no explanation at all.")
    tests: list[tuple[bool, str]] = []
    na, nz = len(a), len(z)
    if na and nz and diff:
        by_count, by_size = (na - nz) * (z[col].mean()), na * (a[col].mean() - z[col].mean())
        tests.append((abs(by_count) >= 0.5 * abs(diff) and by_count * diff > 0, f"{'More' if na > nz else 'Fewer'} rows ({nz} to {na}): explains {by_count / diff:.0%} of the change. Formula: (rows now - rows before) x average before"))
        tests.append((abs(by_size) >= 0.5 * abs(diff) and by_size * diff > 0, f"{'Larger' if by_size > 0 else 'Smaller'} amounts per row ({_shown(z[col].mean())} to {_shown(a[col].mean())}): explains {by_size / diff:.0%}. Formula: rows now x (average now - average before)"))
        for g in [c for c in d.columns if c not in ("_day", "_week", col) and not pd.api.types.is_numeric_dtype(d[c]) and 1 < d[c].nunique() <= max(30, 0.05 * len(d))][:6]:
            part = a.groupby(g)[col].sum().sub(z.groupby(g)[col].sum(), fill_value=0)
            top = part.abs().idxmax()
            share = float(part[top]) / diff
            usual_share = float(z.loc[z[g] == top, col].sum()) / base if base else 0
            tests.append((share >= 0.5 and share > 1.4 * usual_share, f"{g} \"{top}\" ({_shown(float(z.loc[z[g] == top, col].sum()))} to {_shown(float(a.loc[a[g] == top, col].sum()))}): explains {share:.0%}, though it was {usual_share:.0%} of the total before"))
        da, dz = a["_day"].nunique(), z["_day"].nunique()
        tests.append((da != dz and (da - dz) * diff > 0, f"Days with data: {dz} before, {da} now" + ("" if da != dz else ", so no missing days")))
        twice = a.drop(columns=["_week"]).duplicated().sum() - z.drop(columns=["_week"]).duplicated().sum()
        dup = float(a.loc[a.drop(columns=["_week"]).duplicated(), col].sum())
        tests.append((bool(twice > 0 and dup >= 0.3 * abs(diff) and diff > 0), f"Rows entered twice: worth {_shown(dup)} this week"))
        one = float(a[col].max()) if diff > 0 else float(z[col].max())
        rest = na if diff > 0 else nz
        tests.append((rest > 3 and one >= 0.5 * abs(diff), f"A single large row of {_shown(one)} {'this week' if diff > 0 else 'the week before'}"))
        if year is not None and float(w.iloc[-54] if full >= 54 else 0):
            then = float(w.iloc[-53]) - float(w.iloc[-54])
            tests.append((then * diff > 0 and abs(then) >= 0.5 * abs(diff), f"The season: the same week last year moved by {_shown(then)}"))
    holds, fails = [t for ok, t in tests if ok], [t for ok, t in tests if not ok]
    if holds:
        lines += ["Holds up against the data:"] + [f"- {t}." for t in holds]
    if fails:
        lines += ["Doesn't:"] + [f"- {t}." for t in fails]
    lines.append("Why this happened outside the table is a guess: the data shows where it moved, not the reason." if holds else "Nothing in the table explains it. Anything I'd say about the reason is a guess.")
    turn = _turn([float(x) for x in w])
    pic = _chart(w, col, end, turn, p.stem)
    where = re.match(r"(\w[\w ]*) \"(.+?)\"", next((t for t in holds if re.match(r"\w[\w ]* \"", t)), ""))
    act = "Leave it alone and look again next week." if ordinary else f"Look at {where[1]} \"{where[2]}\" first, and ask whoever knows it what was different from {span(0)}." if where else "Remove the rows that are entered twice, then look again." if any("twice" in t for t in holds) else "Check that one large row; without it the picture may be ordinary." if any("single large" in t for t in holds) else "Ask what was different that week before you change anything."
    lines += [f"This week: {act}", f"Watch: {'the number of rows' if any(' rows (' in t for t in holds) else col} by {(end + timedelta(days=7)):%d %B}; above {_shown(usual + 1.5 * noise)} or under {_shown(usual - 1.5 * noise)} would be unusual.", f"The chart is in {pic}."]
    return "\n".join(lines), {"column": col, "now": now, "before": before, "usual": usual, "quality": q, "holds": holds, "fails": fails, "chart": str(pic), "ordinary": ordinary, "turn": turn}


def _turn(v: list[float]) -> int:
    """Where a course breaks into two levels best.

    Args:
        v (list[float]): The weeks, oldest first.

    Returns:
        int: The place of the first week on the new level.
    """
    def off(x: list[float]) -> float:
        """How far values are from their mean, squared and summed.

        Args:
            x (list[float]): The values.

        Returns:
            float: The sum.
        """
        mid = sum(x) / len(x)
        return sum((y - mid) ** 2 for y in x)
    return min(range(1, len(v)), key=lambda k: off(v[:k]) + off(v[k:]))


def _chart(w: Any, col: str, end: Any, turn: int, name: str) -> Path:
    """The weeks as a line, with the turning point marked.

    Args:
        w (Any): Sums by week, oldest first.
        col (str): What it shows.
        end (Any): The last day.
        turn (int): The place of the turning point.
        name (str): For the file.

    Returns:
        Path: The picture.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    last = min(len(w), 26)
    v = [float(x) for x in w][-last:]
    days = [end - timedelta(days=7 * (last - 1 - i)) for i in range(last)]
    at = turn - (len(w) - last)
    fig = Figure(figsize=(8, 4), dpi=140)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.plot(days, v, color="#2f5d8a", linewidth=2, marker="o", markersize=4)
    if at > 0:
        ax.axvline(days[at], color="#b5482e", linestyle="--", linewidth=1.2)
        ax.annotate(f"turning point, week to {days[at]:%d %b}", (days[at], max(v)), xytext=(-6 if at > last / 2 else 6, 6), textcoords="offset points", color="#b5482e", fontsize=9, ha="right" if at > last / 2 else "left")
    ax.set_title(f"{col} by week", loc="left", fontsize=12, pad=18)
    ax.set_ylim(bottom=min(0, min(v)))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlabel("week ending")
    fig.autofmt_xdate()
    fig.tight_layout()
    out = new("hephaestus", f"{name} {col} by week.png")
    fig.savefig(out)
    return out
