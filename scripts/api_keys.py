#!/usr/bin/env python3
"""
scripts/api_keys.py

Sets up the free services on the internet (core/api_catalogue.py).

    python scripts/api_keys.py                   what is connected and what waits for a key
    python scripts/api_keys.py setup             goes through the most useful ones, one by one
    python scripts/api_keys.py set TMDB_API_KEY  asks for a key without showing it and saves it in .env
    python scripts/api_keys.py test [service]    asks each connected service one small thing
    python scripts/api_keys.py remove NAME       takes a key out of .env
    python scripts/api_keys.py guide             writes docs/API_KEYS.md again

A key is never printed. Restart Hestia after a change.
"""
from __future__ import annotations

import argparse
import getpass
import os
import re
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import api_hub as hub  # noqa: E402
from core.api_catalogue import GROUPS, NOT_FREE, SERVICES, Service, owners  # noqa: E402

ENV = ROOT / ".env"
GUIDE = ROOT / "docs" / "API_KEYS.md"
#: The ones that bring most for five minutes of work, in this order.
FIRST = ("groq", "gemini", "openrouter", "tinyfish", "tmdb", "omdb", "cricketdata", "finnhub", "virustotal", "tomtom", "waqi", "nasa", "openalex", "wolfram")


#: Keys of services Hestia doesn't use any more.
OLD = ("SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET", "BRAVE_API_KEY", "SERPER_API_KEY")


def save(name: str, value: str) -> None:
    """Put a line into .env, keeping everything else as it is.

    Args:
        name (str): The name of the key.
        value (str): The key; "" takes the line out.

    Raises:
        ValueError: When the name or key can't be right.
    """
    if not re.fullmatch(r"[A-Z][A-Z0-9_]+", name):
        raise ValueError(f"{name} isn't the name of a key")
    if re.search(r"[\s\"'\\]", value):
        raise ValueError("A key has no spaces or quotes. Copy it again")
    raw = ENV.read_bytes().decode("utf-8") if ENV.exists() else ""
    end = "\r\n" if "\r\n" in raw or (not raw and os.name == "nt") else "\n"
    lines = raw.splitlines()
    at = [i for i, x in enumerate(lines) if re.match(rf"\s*(?:export\s+)?{name}\s*=", x)]
    if value and at:
        lines[at[0]] = f"{name}={value}"
        at = at[1:]
    elif value:
        lines.append(f"{name}={value}")
    lines = [x for i, x in enumerate(lines) if i not in at]
    part = ENV.with_name(ENV.name + ".part")
    part.write_bytes((end.join(lines) + end).encode("utf-8"))
    if os.name != "nt":
        part.chmod(0o600)
    os.replace(part, ENV)


def ask_for(s: Service, names: list[str], look: bool = True) -> bool:
    """Ask for the keys of one service and try them.

    Args:
        s (Service): The service.
        names (list[str]): Its keys.
        look (bool): Test it afterwards. Defaults to ``True``.

    Returns:
        bool: False when nothing was entered.
    """
    for name in names:
        value = getpass.getpass(f"  {name} (not shown while you paste; Enter skips): ").strip()
        if not value:
            return False
        try:
            save(name, value)
        except ValueError as exc:
            print(f"  {exc}.")
            return False
        os.environ[name] = value
        print(f"  Saved in .env ({len(value)} characters).")
    if look and s.probe:
        ok, why = hub.test(s.id)
        print(f"  {s.name}: {why}.")
    return True


def show() -> None:
    """Print the state of every service."""
    rows = {r["id"]: r for r in hub.overview()}
    for g in GROUPS:
        print(f"\n{g}")
        for s in SERVICES:
            if s.group == g:
                r = rows[s.id]
                print(f"  {r['state']:<20} {s.name:<38} {', '.join(s.env)}")
    left = [n for n in OLD if hub.key(n)]
    if left:
        print(f"\nNo longer used, so you can take them out: python scripts/api_keys.py remove {' '.join(left)}")
    print("\npython scripts/api_keys.py setup goes through the most useful ones; docs/API_KEYS.md has the steps for all.")


def setup() -> None:
    """Go through the most useful services that have no key yet."""
    todo = [hub.service(n) for n in FIRST if not all(hub.key(e) for e in hub.service(n).env)]
    if not todo:
        print("The most useful ones are all connected. docs/API_KEYS.md has the others.")
        return
    print(f"{len(todo)} services. Each takes a minute or two; Enter skips one, Ctrl+C stops.")
    for s in todo:
        print(f"\n{s.name}: {s.does}. {'Free: ' + s.limit + '.' if s.limit else ''}")
        for i, t in enumerate(s.steps, 1):
            print(f"  {i}. {t}")
        if input(f"  Open {s.site} in the browser? [y/N] ").strip().lower().startswith("y"):
            webbrowser.open(s.site)
        ask_for(s, list(s.env))
    print("\nRestart Hestia and say \"test my api keys\".")


def test(only: str) -> int:
    """Test one service or all that have a key.

    Args:
        only (str): A service, or "" for all.

    Returns:
        int: 1 when one fails.
    """
    if only:
        s = hub.find(only)
        if not s:
            print(f"There is no service called {only}.")
            return 1
        todo = [s]
    else:
        todo = [s for s in SERVICES if s.probe and (s.auth in ("none", "optional") or all(hub.key(e) for e in s.env))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(zip(todo, pool.map(lambda s: hub.test(s.id), todo)))
    for s, (ok, why) in got:
        print(f"  {'ok  ' if ok else 'FAIL'} {s.name}" + ("" if ok else f": {why}"))
    bad = sum(not ok for _, (ok, _) in got)
    print(f"{len(got) - bad} of {len(got)} work.")
    return 1 if bad else 0


def _entry(s: Service) -> list[str]:
    """One service with a key, as the guide shows it.

    Args:
        s (Service): The service.

    Returns:
        list[str]: Lines of Markdown.
    """
    out = [f"#### {s.name}", "", f"{s.does}." + (f" Say \"{s.say}\"." if s.say else ""), ""]
    out += [f"1. Open <{s.site}>."] + [f"{i}. {t}" for i, t in enumerate(s.steps, 2)]
    if s.auth == "local" or s.id == "google":
        if not s.env:
            out += [""] + _facts(s)
            return out
    out.append(f"{len(s.steps) + 2}. Run `python scripts/api_keys.py set {' '.join(s.env)}` and paste {'it' if len(s.env) == 1 else 'them one after the other'}.")
    return out + [""] + _facts(s)


def _facts(s: Service) -> list[str]:
    """Limit, privacy and remarks of a service.

    Args:
        s (Service): The service.

    Returns:
        list[str]: Lines of Markdown.
    """
    parts = [f"Used by {' and '.join(o.capitalize() for o in owners(s))}."] + ([f"Free: {s.limit}."] if s.limit else []) + [f"It gets to see: {s.gets}."] + ([s.note] if s.note else []) + ([f"Checked: {s.seen}."] if s.seen else [])
    return [" ".join(parts), ""]


def render() -> str:
    """The guide, written from the catalogue.

    Returns:
        str: Markdown.
    """
    keyless = [s for s in SERVICES if s.auth in ("none", "optional")]
    keyed = [s for s in SERVICES if s.auth in ("key", "login", "optional")]
    new = sum(s.new for s in SERVICES)
    say = lambda s: f"\"{s.say}\"" if s.say else ""                          # noqa: E731
    rows_of: dict[str, list[str]] = {}
    for s in SERVICES:
        for o in owners(s):
            rows_of.setdefault(o, []).append(s.name.split(" (")[0] + ("*" if s.auth in ("key", "login") else ""))
    by_module = "| Module | Services (* needs a key) |\n|---|---|\n" + "\n".join(f"| **{o.capitalize()}** | {', '.join(n)} |" for o, n in sorted(rows_of.items()))
    out = [f"""# Services on the internet and their keys

Hestia knows {len(SERVICES)} services: {len(SERVICES) - new} she had before and {new} new ones. {len(keyless)} of them work right away. The others need a key, which is a kind of password a service gives you so that it can count your requests. All of them can be used for nothing; none of them wants a card or a subscription. (Zerodha is for you only if you have an account there anyway.)

This file is written by `python scripts/api_keys.py guide` from `core/api_catalogue.py`; change it there.

## In ten minutes

1. Open a terminal in Hestia's folder with its environment active, and run `pip install -r requirements.txt` once.
2. Run `python scripts/api_keys.py setup`. It goes through the {len(FIRST)} most useful services: it shows the steps, opens the page if you like, takes the key and tries it. Enter skips one.
3. Restart Hestia.
4. Say "test my api keys". She tells you which ones work.

You don't need them all. For most evenings these are enough: {', '.join(hub.service(n).name for n in FIRST[:7])}.

## Everyday commands

| Command | What it does |
|---|---|
| `python scripts/api_keys.py` | Shows what is connected and what waits for a key |
| `python scripts/api_keys.py set TMDB_API_KEY` | Takes a key without showing it, saves it in `.env` and tries it |
| `python scripts/api_keys.py test` | Asks every service one small thing; `test tmdb` only that one |
| `python scripts/api_keys.py remove TMDB_API_KEY` | Takes a key out again |

In the chat: "show my api keys", "how do I get a key for TMDB", "test my api keys".

## Rules worth knowing

- **Never type a key into the chat.** It would stay in the history. The script above is the place for it.
- Keys are kept in the file `.env` on your laptop. Don't send that file to anybody and don't put it on GitHub. `python scripts/vault.py put TMDB_API_KEY` keeps a key encrypted instead; Hestia looks in both places.
- A key goes only to the service it belongs to, and never into a log or an answer.
- If a key leaks, make a new one on the page of the service and delete the old one there.
- Hestia counts her requests and stops at the free limit, so nothing can cost money by accident. What is used up comes back the next day.
- To switch a service off, name it in `config/laptop_config.yaml`:

```yaml
apis:
  off: [mymemory, zenodo]
```

- Limits and pages change. If a step doesn't fit any more, the service's own page is right.

"Checked: answered" means its real answer was read on that day. "Checked: terms" means its free offer was looked up then. Without a remark, the entry follows the service's published documentation and hasn't been tried.

## The free language models

Hestia thinks on your laptop. With a free key you can also ask a much larger model on the internet:

- "ask the cloud why bearings fail" asks the first one that answers, in this order: {', '.join(hub.service(n).name for n in __import__('core.free_models', fromlist=['CHAIN']).CHAIN)}. When one has reached its limit, the next one is asked.
- "ask gemini ..." or "ask groq ..." asks only that one.

Only the words after "ask the cloud" are sent: no notes, no files, nothing from the conversation. If you also want her to use them by herself for hard questions that hold nothing about you, add this to the config:

```yaml
models:
  free:
    enabled: true
```

## Which module uses what

{by_module}

The other modules (Oracle, Tethys, Hecate) work on your laptop and need no service.

## Works without a key

| Service | For | Try |
|---|---|---|"""]
    for g in GROUPS:
        rows = [s for s in keyless if s.group == g]
        out += [f"| **{g}** | | |"] * bool(rows) + [f"| [{s.name}]({s.site}) | {s.does}{' (more with a key)' if s.auth == 'optional' else ''} | {say(s)} |" for s in rows]
    local = [s for s in SERVICES if s.auth == "local"]
    out += ["", "What each of them gets to see, and remarks:", ""]
    out += [f"- **{s.name}** ({', '.join(o.capitalize() for o in owners(s))}): {s.gets}." + (f" Limit: {s.limit}." if s.limit else "") + (f" {s.note}" if s.note else "") + (f" Checked: {s.seen}." if s.seen else "") for s in keyless]
    out += ["", "## In your own house", ""]
    for s in local:
        if s.env or len(s.steps) > 1:
            out += _entry(s)
        else:
            out += [f"#### {s.name}", "", f"{s.does}." + (f" {' '.join(s.steps)}" if s.steps else "") + (f" Say \"{s.say}\"." if s.say else "") + (f" {s.note}" if s.note else ""), ""]
    out += ["## Services with a key, step by step", "", "The first step is always the page to open; the last one saves the key.", ""]
    for g in GROUPS:
        rows = [s for s in keyed if s.group == g]
        if rows:
            out += [f"### {g}", ""]
            for s in rows:
                out += _entry(s)
    out += ["## Other names in .env that aren't services", "",
            "| Name | What it is |", "|---|---|",
            "| `HESTIA_WEB_PASSWORD`, `HESTIA_WEB_SECRET`, `HESTIA_WEB_API_KEY` | Your own login for the web page, what signs its cookie, and a key for your own scripts |",
            "| `HESTIA_SYNC_API_KEY` | Shared secret between your own devices |",
            "| `HESTIA_DATA_KEY` | Opens the encrypted fields in the databases. Keep a copy outside the laptop |",
            "| `ANTHROPIC_API_KEY` | Only if you pay for Anthropic's models |", "",
            "## Often called free, but not used", ""]
    out += [f"- **{n}**: {why}" for n, why in NOT_FREE]
    out += ["", "## When something doesn't work", "",
            "| What you see | What to do |", "|---|---|",
            "| \"didn't accept the key\" | Copy it again without a space at the end. Some keys need a confirmed e-mail address; OpenWeather's work only after up to two hours. |",
            "| \"free limit is reached\" | Wait until tomorrow, or connect a second service of the same group. |",
            "| \"can't reach\" | Look whether the internet works, then whether the service is down. For most things Hestia asks the next service by herself. |",
            "| \"needs a free key\" although you set one | Restart Hestia; `.env` is read at the start. |",
            "| \"answered in a form I don't know\" | The service has changed. Tell me which one, or switch it off. |", ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).rstrip() + "\n"


def main() -> int:
    """Run a command.

    Returns:
        int: The exit code.
    """
    ap = argparse.ArgumentParser(description="Set up the free services on the internet.")
    ap.add_argument("what", nargs="?", default="list", choices=["list", "setup", "set", "test", "remove", "guide"])
    ap.add_argument("names", nargs="*", help="names of keys, or a service for test")
    a = ap.parse_args()
    if a.what == "guide":
        GUIDE.write_text(render(), encoding="utf-8", newline="\n")
        print(f"Wrote {GUIDE.relative_to(ROOT)}.")
        return 0
    try:
        from dotenv import load_dotenv
        load_dotenv(ENV)
    except ImportError:
        print("pip install python-dotenv first, or .env isn't read.")
    try:
        from core.vault import Vault
        if (ROOT / "data" / "vault" / "vault.json").exists():
            hub.configure({}, Vault(str(ROOT / "data" / "vault")), str(ROOT / "data" / "apis" / "usage.json"))
    except Exception as exc:
        print(f"The vault can't be opened ({type(exc).__name__}); only .env is read.")
    try:
        if a.what == "list":
            show()
        elif a.what == "setup":
            setup()
        elif a.what == "test":
            return test(" ".join(a.names))
        elif not a.names:
            ap.error("name the key, for example TMDB_API_KEY")
        elif a.what == "remove":
            for n in a.names:
                save(n, "")
                print(f"{n} is no longer in .env.")
        else:
            for s in dict.fromkeys(next((s for s in SERVICES if n in s.env), None) for n in a.names):
                if s is None:
                    print("No service uses a key with that name. docs/API_KEYS.md lists them.")
                    return 1
                ask_for(s, [n for n in a.names if n in s.env])
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. What was saved stays.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
