#!/usr/bin/env python3
"""
scripts/build_reference.py

Write the code reference under ``docs/reference/`` from the docstrings, without running any of the code.

    python scripts/build_reference.py           # rewrite it
    python scripts/build_reference.py --check   # exit 1 if it is out of date

There is one page for each Python file, in the same folders, an index (``docs/reference/README.md``), and ``docs/reference/search.html``,
which finds any function by its name or by what it does. Open that file in a browser; it needs no internet and no server.
It also writes ``docs/MODULES.md``, which introduces every module: the text in ``docs/modules.yaml``, and the facts in each ``manifest.yaml``.
Run this after changing a docstring or a function's arguments.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Union

import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "reference"
#: The folders and files that belong to Hestia, in the order of the index.
AREAS = (("Starting points", ("main.py", "web_ui.py", "api.py", "audit_secrets.py", "run_tests.py")), ("core", ("core",)), ("modules", ("modules",)),
         ("companion", ("companion",)), ("scripts", ("scripts",)), ("skills", ("skills",)))
_SECTION = re.compile(r"^(Args|Returns|Yields|Raises):\s*$")
Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]


@dataclass
class Entry:
    """One class or function."""

    name: str
    signature: str
    doc: str
    is_class: bool = False
    inside: list["Entry"] = field(default_factory=list)


@dataclass
class Page:
    """One Python file."""

    path: str
    doc: str
    entries: list[Entry]

    @property
    def target(self) -> str:
        """Where the page goes, below ``docs/reference``.

        Returns:
            str: Such as ``core/alexa.md``.
        """
        return self.path[:-3] + ".md"

    @property
    def summary(self) -> str:
        """What the file is for, in one sentence.

        Returns:
            str: The first sentence of its description that isn't its own name.
        """
        parts = [p for p in re.split(r"\n\s*\n", self.doc) if not re.fullmatch(r"[\w./-]+\.py", p.strip())]
        text = re.sub(r"^[\w./-]+\.py\s*(?:-|\u2014|:)?\s*", "", " ".join(parts[0].split())) if parts else ""
        m = re.match(r"(.+?[.!?])(?=\s|$)", text)
        return m[1] if m else text.rstrip(":")


def signature(node: Function) -> str:
    """Write a function's name with its arguments and what it returns.

    Args:
        node (Function): The function.

    Returns:
        str: One line, such as ``plural(n: int, one: str) -> str``.
    """
    args = ast.unparse(node.args)
    args = re.sub(r"^(self|cls)(, |$)", "", args)
    back = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{'async ' if isinstance(node, ast.AsyncFunctionDef) else ''}{node.name}({args}){back}"


def entries(body: Sequence[ast.stmt]) -> list[Entry]:
    """Collect the classes and functions of a file or class. Functions inside functions are explained in the code only.

    Args:
        body (Sequence[ast.stmt]): The statements.

    Returns:
        list[Entry]: In the order of the file.
    """
    out = []
    for node in body:
        if isinstance(node, (ast.If, ast.Try)):
            out += entries(node.body)
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            out.append(Entry(node.name, f"class {node.name}" + (f"({bases})" if bases else ""), ast.get_docstring(node) or "", True, entries(node.body)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(Entry(node.name, signature(node), ast.get_docstring(node) or ""))
    return out


def pages(root: Path = ROOT) -> Iterator[Page]:
    """Read every file of Hestia.

    Args:
        root (Path): The project's folder. Defaults to ``ROOT``.

    Yields:
        Page: One page for each file with anything in it.
    """
    for _, places in AREAS:
        for place in places:
            p = root / place
            for f in [p] if p.is_file() else sorted(p.rglob("*.py")):
                if "__pycache__" in f.parts:
                    continue
                tree = ast.parse(f.read_text(encoding="utf-8"))
                page = Page(f.relative_to(root).as_posix(), ast.get_docstring(tree) or "", entries(tree.body))
                if page.entries or (page.doc and f.name != "__init__.py"):
                    yield page


def doc_lines(doc: str) -> list[str]:
    """Turn a Google-style docstring into Markdown.

    Args:
        doc (str): The docstring.

    Returns:
        list[str]: The text, and a list for arguments, results and errors.
    """
    out: list[str] = []
    part = ""
    for line in doc.splitlines():
        m = _SECTION.match(line)
        if m:
            part = m[1]
            out += ["", f"**{'Arguments' if part == 'Args' else part}**", ""]
        elif part and line.startswith("    ") and not line.startswith("     "):
            text = line.strip()
            named = re.match(r"(\*{0,2}\w+)\s*(?:\(((?:[^()]|\([^()]*\))*)\))?:\s*(.*)", text) if part in ("Args", "Raises") else None
            if named:
                out.append(f"- `{named[1]}`" + (f" (`{named[2]}`)" if named[2] else "") + f": {named[3]}")
            else:
                typed = re.match(r"((?:[\w.]+|'[^']+')(?:\[.*?\])?(?: \| [\w.\[\], ]+)*): (.*)", text)
                out.append(f"- `{typed[1]}`: {typed[2]}" if typed else f"- {text}")
        elif part and line.startswith("     "):
            out.append("  " + line.strip())
        else:
            if line.strip():
                part = ""
            out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return out


def page_text(page: Page) -> str:
    """Write the page of one file.

    Args:
        page (Page): What was read from it.

    Returns:
        str: Markdown.
    """
    up = "../" * page.path.count("/")
    lines = [f"# {page.path}", "", f"[Source]({up}../../{page.path}) · [Index]({up}README.md)", ""]
    text = re.sub(rf"\A{re.escape(page.path)}\s*\n+", "", page.doc)
    lines += doc_lines(text) + [""]

    def write(e: Entry, level: int, prefix: str = "") -> None:
        """Write one entry and what is inside it.

        Args:
            e (Entry): The entry.
            level (int): How deep the heading is.
            prefix (str): The class it belongs to. Defaults to ``''``.
        """
        lines.extend([f"{'#' * level} {prefix}{e.name}", "", "```python", e.signature, "```", ""])
        lines.extend(doc_lines(e.doc) + [""])
        for x in e.inside:
            write(x, min(level + 1, 5), f"{e.name}." if e.is_class else "")

    for e in page.entries:
        write(e, 2)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip() + "\n"


def index_text(all_pages: Sequence[Page]) -> str:
    """Write the index.

    Args:
        all_pages (Sequence[Page]): Every page.

    Returns:
        str: Markdown.
    """
    count = sum(1 + len(e.inside) for p in all_pages for e in p.entries)
    lines = ["# Code reference", "", "Generated by `python scripts/build_reference.py` from the docstrings; don't edit it by hand.", "",
             f"{len(all_pages)} files with {count:,} classes and functions. New to the code? Read [START_HERE.md](../START_HERE.md) first.", "",
             "To find something by name or by what it does, open `docs/reference/search.html` in a browser.", ""]
    groups: dict[str, list[Page]] = {}
    for p in all_pages:
        parts = p.path.split("/")
        name = "Starting points" if len(parts) == 1 else "/".join(parts[:2]) if parts[0] == "modules" and len(parts) > 2 else parts[0]
        groups.setdefault(name, []).append(p)
    for name, rows in groups.items():
        lines += [f"## {name}", "", "| File | What it is for |", "|---|---|"]
        lines += [f"| [{p.path}]({p.target}) | {p.summary.replace('|', chr(92) + '|')} |" for p in rows] + [""]
    return "\n".join(lines).rstrip() + "\n"


_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Hestia: find a function</title>
<style>:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1rem}input{font:inherit;width:100%;box-sizing:border-box;padding:.6rem .8rem;border:1px solid #8888;border-radius:.5rem}
article{border-top:1px solid #8884;padding:.7rem 0}code{font-family:ui-monospace,monospace;overflow-wrap:anywhere}p{margin:.2rem 0}small{opacity:.75}#n{margin:.6rem 0}</style></head><body>
<h1>Find a function</h1><label for="q">A name, or words for what it does</label><input id="q" type="search" autofocus placeholder="reminder, loan, _dispatch_primary"><p id="n" role="status"></p><main id="r"></main>
<script id="d" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('d').textContent),q=document.getElementById('q'),r=document.getElementById('r'),n=document.getElementById('n');
const L=D.rows.map(x=>(x[1]+' '+x[3]+' '+D.files[x[0]]).toLowerCase());
function el(t,s,h){const e=document.createElement(t);if(s)e.textContent=s;if(h)e.href=h;return e}
function go(){const w=q.value.toLowerCase().split(/\\s+/).filter(Boolean);r.textContent='';if(!w.length){n.textContent=D.rows.length+' functions and classes';return}
const hit=[];for(let i=0;i<L.length;i++)if(w.every(x=>L[i].includes(x)))hit.push(i);
hit.sort((a,b)=>w.filter(x=>D.rows[b][1].toLowerCase().includes(x)).length-w.filter(x=>D.rows[a][1].toLowerCase().includes(x)).length);
n.textContent=hit.length+' found'+(hit.length>100?', the first 100 shown':'');
for(const i of hit.slice(0,100)){const x=D.rows[i],f=D.files[x[0]],a=el('article'),p=el('p');p.append(el('code',x[2]));a.append(p,el('p',x[3]));const s=el('small');s.append(el('a',f,f.slice(0,-3)+'.md'));a.append(s);r.append(a)}}
q.addEventListener('input',go);go()</script></body></html>
"""


def search_text(all_pages: Sequence[Page]) -> str:
    """Write the page that finds functions.

    Args:
        all_pages (Sequence[Page]): Every page.

    Returns:
        str: HTML that needs nothing else.
    """
    rows = []

    def add(number: int, e: Entry, prefix: str = "") -> None:
        """Add an entry and what is inside it.

        Args:
            number (int): The number of its file.
            e (Entry): The entry.
            prefix (str): The class it belongs to. Defaults to ``''``.
        """
        rows.append([number, prefix + e.name, prefix + e.signature if prefix else e.signature, " ".join(e.doc.split("\n\n")[0].split())])
        for x in e.inside:
            add(number, x, e.name + ".")

    for i, p in enumerate(all_pages):
        for e in p.entries:
            add(i, e)
    data = json.dumps({"files": [p.path for p in all_pages], "rows": rows}, ensure_ascii=False, separators=(",", ":"))
    return _HTML.replace("__DATA__", data.replace("&", "\\u0026").replace("<", "\\u003c"))


def guide_text(all_pages: Sequence[Page], root: Path = ROOT) -> str:
    """Write the page that introduces the modules.

    Args:
        all_pages (Sequence[Page]): Every page, for what each file is for.
        root (Path): The project's folder. Defaults to ``ROOT``.

    Returns:
        str: Markdown.
    """
    about = yaml.safe_load((root / "docs" / "modules.yaml").read_text(encoding="utf-8"))
    sums = {p.path: p.summary for p in all_pages}

    def names(items: Any) -> str:
        """Write names or the names of described things as code.

        Args:
            items (Any): Names, or dictionaries with a ``name``.

        Returns:
            str: Such as ```a`, `b```.
        """
        return ", ".join(f"`{i['name'] if isinstance(i, dict) else i}`" for i in items or [])

    lines = ["# The modules, one by one", "", "Written by `python scripts/build_reference.py` from `docs/modules.yaml` and each module's `manifest.yaml`; don't edit it by hand.", "",
             "For each god: what is his or her business, how it works, what to say, and which files to open first. Every single ability is in [god_function.md](../god_function.md), "
             "every function in the [code reference](reference/README.md). New here? Read [START_HERE.md](START_HERE.md) first.", "", "| Module | Looks after |", "|---|---|"]
    facts = {}
    for m, a in about.items():
        f = root / "modules" / m / "manifest.yaml"
        facts[m] = yaml.safe_load(f.read_text(encoding="utf-8")) if f.exists() else {}
        anchor = re.sub(r"[^a-z0-9 -]", "", a["title"].lower()).replace(" ", "-")
        lines.append(f"| [{m.capitalize()}](#{anchor}) | {facts[m].get('domain', 'Conversation, inbox, undo, devices, jobs, and the calls to all other modules.')} |")
    for m, a in about.items():
        d = facts[m]
        lines += ["", f"## {a['title']}", "", a["how"].strip(), ""]
        lines += ["**Say, for example:** " + " · ".join(f'"{t}"' for t in a["try"]), ""]
        lines += [f"**{k}:** {a[v]}" + "\n" for k, v in (("Needs", "needs"), ("Keep in mind", "note")) if a.get(v)]
        lines += ["| Read first | What it is for |", "|---|---|"]
        for r in a["read"]:
            path = r if r.startswith("core/") else f"modules/{m}/{r}"
            lines.append(f"| [`{path}`](reference/{path[:-3]}.md) | {sums[path].replace('|', chr(92) + '|')} |")
        lines.append("")
        rows = [("Not its business", "; ".join(d.get("never_owns") or [])), ("Keeps in `data/`", names(d.get("data_paths"))), ("Others may ask", names(d.get("queries_exposed"))),
                ("Tells others", names(d.get("publishes"))), ("Listens to", names(d.get("subscribes")))]
        lines += [f"- {k}: {v}" for k, v in rows if v]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip() + "\n"


def render(root: Path = ROOT) -> dict[str, str]:
    """Write everything, in memory.

    Args:
        root (Path): The project's folder. Defaults to ``ROOT``.

    Returns:
        dict[str, str]: The text of each file by its place below ``docs/reference``.
    """
    all_pages = list(pages(root))
    return {**{p.target: page_text(p) for p in all_pages}, "README.md": index_text(all_pages), "search.html": search_text(all_pages), "../MODULES.md": guide_text(all_pages, root)}


def stale(files: dict[str, str], out: Path = OUT) -> list[str]:
    """Name what doesn't match the code.

    Args:
        files (dict[str, str]): How the files should be.
        out (Path): Where they are. Defaults to ``OUT``.

    Returns:
        list[str]: Missing, outdated and superfluous files.
    """
    there = {f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file()} if out.exists() else set()
    return sorted([n for n, t in files.items() if not (out / n).exists() or (out / n).read_text(encoding="utf-8") != t] + [n for n in there if n not in files])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Rewrite or check the reference.

    Args:
        argv (Optional[Sequence[str]]): Command-line arguments; those of the program when left out.

    Returns:
        int: The exit code: 0 when all went well, 1 when ``--check`` finds something outdated.
    """
    ap = argparse.ArgumentParser(description="Write the code reference from the docstrings.")
    ap.add_argument("--check", action="store_true", help="only say whether it is out of date")
    a = ap.parse_args(argv)
    files = render()
    old = stale(files)
    if a.check:
        print(f"{len(old)} file(s) out of date; run python scripts/build_reference.py" if old else "The code reference is up to date.")
        return 1 if old else 0
    for name in old:
        f = OUT / name
        if name in files:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(files[name], encoding="utf-8", newline="\n")
        else:
            f.unlink()
    print(f"Wrote {len([n for n in old if n in files])} of {len(files)} files to docs/reference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
