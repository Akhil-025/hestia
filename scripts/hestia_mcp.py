#!/usr/bin/env python3
"""
scripts/hestia_mcp.py

Connects AI apps on this computer to Hestia. The app starts this small program itself and talks to it; the program passes every message on
to Hestia, who must be running. It needs nothing but Python.

    python scripts/hestia_mcp.py --setup claude           the Claude desktop app
    python scripts/hestia_mcp.py --setup claude-code      Claude Code
    python scripts/hestia_mcp.py --setup cursor           Cursor
    python scripts/hestia_mcp.py --setup other            shows the settings for any other app
    python scripts/hestia_mcp.py --apps                   which apps are connected
    python scripts/hestia_mcp.py --remove claude          shut one out
    python scripts/hestia_mcp.py --test                   try the connection
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOWN = "Hestia isn't running. The owner has to start her (python main.py); then try again."


def address() -> str:
    """Where Hestia listens.

    Returns:
        str: The address, from ``HESTIA_MCP_URL`` or the config.
    """
    if url := os.environ.get("HESTIA_MCP_URL"):
        return url
    port = 5000
    try:
        import yaml
        port = int(((yaml.safe_load((ROOT / "config" / "laptop_config.yaml").read_text(encoding="utf-8")) or {}).get("webui") or {}).get("port") or 5000)
    except Exception:                                                                # without the file or PyYAML, the usual port
        port = 5000
    return f"http://127.0.0.1:{port}/mcp"


def ask(msg: dict, url: str, key: str, timeout: float = 60.0) -> Optional[dict]:
    """Pass a message on to Hestia.

    Args:
        msg (dict): The message.
        url (str): Her address.
        key (str): The app's key.
        timeout (float): Seconds. Defaults to ``60.0``.

    Returns:
        Optional[dict]: Her answer; None for a notification.

    Raises:
        OSError: When she can't be reached.
    """
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    head = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "Authorization": f"Bearer {key}"}
    if version := meta.get("io.modelcontextprotocol/protocolVersion"):
        head.update({"MCP-Protocol-Version": str(version), "Mcp-Method": str(msg.get("method"))})
        if (name := params.get("name") or params.get("uri")) and msg.get("method") in ("tools/call", "prompts/get", "resources/read"):
            head["Mcp-Name"] = str(name)
    req = urllib.request.Request(url, json.dumps(msg).encode(), head)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))            # she is on this computer, never behind a proxy
    try:
        with opener.open(req, timeout=timeout) as r:
            body = r.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
    return json.loads(body) if body.strip() else None


def alone(msg: dict, why: str) -> Optional[dict]:
    """Answer without Hestia, so that the app stays connected until she runs.

    Args:
        msg (dict): The message.
        why (str): Why she doesn't answer.

    Returns:
        Optional[dict]: The answer; every tool says what to do.
    """
    from core.mcp import protocol
    return protocol.answer(msg, lambda tool, args: {"text": why, "data": {"status": "failed", "text": why}, "error": True})


def serve(lines: Any, out: Callable[[str], Any], url: str, key: str) -> None:
    """Pass messages on until the app closes the connection.

    Args:
        lines (Any): What the app writes, one message a line.
        out (Callable[[str], Any]): Writes an answer.
        url (str): Hestia's address.
        key (str): The app's key.
    """
    lock = threading.Lock()

    def one(msg: Any) -> None:
        """Answer one message.

        Args:
            msg (Any): The message.
        """
        if not isinstance(msg, dict):
            got: Optional[dict] = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Not a request"}}
        else:
            try:
                got = ask(msg, url, key)
                if got is not None and "id" in msg and got.get("id") is None and "error" in got:       # refused at the door
                    got = alone(msg, str(got["error"].get("message")))
            except (OSError, ValueError):
                got = alone(msg, DOWN)
        if got is not None and (not isinstance(msg, dict) or "id" in msg):
            with lock:
                out(json.dumps(got, ensure_ascii=False) + "\n")
    threads = []
    for line in lines:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            with lock:
                out(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "The message isn't JSON"}}) + "\n")
            continue
        t = threading.Thread(target=one, args=(msg,), daemon=True)                                # a long answer doesn't hold up the others
        t.start()
        threads = [x for x in threads if x.is_alive()] + [t]
    for t in threads:
        t.join(65)


def places() -> dict[str, Path]:
    """Where the apps keep their settings.

    Returns:
        dict[str, Path]: The app and its file.
    """
    home = Path.home()
    claude = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming") / "Claude" if sys.platform == "win32" else home / "Library" / "Application Support" / "Claude" if sys.platform == "darwin" else home / ".config" / "Claude"
    return {"claude": claude / "claude_desktop_config.json", "cursor": home / ".cursor" / "mcp.json"}


def entry(key: str) -> dict:
    """How an app starts this program.

    Args:
        key (str): The app's key.

    Returns:
        dict: ``command``, ``args`` and ``env``.
    """
    return {"command": sys.executable, "args": [str(Path(__file__).resolve())], "env": {"HESTIA_MCP_KEY": key}}


def put(path: Path, key: str) -> None:
    """Add Hestia to the settings of an app. Everything else in them stays, and the old file is kept beside it.

    Args:
        path (Path): The file.
        key (str): The app's key.

    Raises:
        ValueError: When the file isn't what it should be.
    """
    have: Any = {}
    if path.exists() and (old := path.read_text(encoding="utf-8-sig")).strip():
        try:
            have = json.loads(old)
        except ValueError:
            raise ValueError(f"{path} can't be read as JSON, so I didn't touch it. Mend it, or add the settings by hand with --setup other") from None
        if not isinstance(have, dict) or not isinstance(have.get("mcpServers", {}), dict):
            raise ValueError(f"{path} doesn't look like the settings of an app, so I didn't touch it")
        shutil.copy2(path, path.with_name(path.name + ".before-hestia"))
    path.parent.mkdir(parents=True, exist_ok=True)
    have.setdefault("mcpServers", {})["hestia"] = entry(key)
    path.write_text(json.dumps(have, indent=2, ensure_ascii=False), encoding="utf-8")


def setup(name: str) -> int:
    """Connect an app.

    Args:
        name (str): ``claude``, ``claude-code``, ``cursor`` or a name of your own.

    Returns:
        int: 0 when it worked.
    """
    from core.mcp import clients
    key = clients.add(name)
    if name in places():
        try:
            put(places()[name], key)
        except (ValueError, OSError) as exc:
            clients.remove(name)
            print(exc)
            return 1
        print(f"{name} is connected. Close it completely and open it again, and keep Hestia running.\nChanged: {places()[name]}")
    elif name == "claude-code" and (exe := shutil.which("claude")):
        e = entry(key)
        r = subprocess.run([exe, "mcp", "add", "--scope", "user", "--transport", "stdio", "hestia", "--env", f"HESTIA_MCP_KEY={key}", "--", e["command"], *e["args"]], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            clients.remove(name)
            print("Claude Code didn't take it:", (r.stderr or r.stdout).strip()[:400])
            return 1
        print("Claude Code is connected. Type /mcp in it to see Hestia.")
    else:
        print(f"Put this into the settings of {name}. The key is shown only now:\n" + json.dumps({"mcpServers": {"hestia": entry(key)}}, indent=2))
    print("\nIt can use the calculators and public facts. Your own things are closed until you tell Hestia, for example: \"let AI apps read my calendar\".")
    return 0


def test() -> int:
    """Try the whole way with a key that ends at once.

    Returns:
        int: 0 when it works.
    """
    from core.mcp import clients
    key = clients.add("connection test")
    try:
        got = ask({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "hestia_do", "arguments": {"request": "what is 15 percent of 2400"}}}, address(), key) or {}
        text = str(((got.get("result") or {}).get("content") or [{}])[0].get("text") or (got.get("error") or {}).get("message") or "")
        print(f"Hestia answers: {text}")
        return 0 if "360" in text else 1
    except (OSError, ValueError):
        print(DOWN)
        return 1
    finally:
        clients.remove("connection test")


def main(argv: Optional[list[str]] = None) -> int:
    """The command line. Without arguments it serves the app that started it.

    Args:
        argv (Optional[list[str]]): The arguments. Optional.

    Returns:
        int: 0 when it worked.
    """
    ap = argparse.ArgumentParser(description="Connect AI apps to Hestia.")
    ap.add_argument("--setup", metavar="APP", help="claude, claude-code, cursor, or a name for another app")
    ap.add_argument("--remove", metavar="APP", help="shut an app out")
    ap.add_argument("--apps", action="store_true", help="show the connected apps")
    ap.add_argument("--test", action="store_true", help="try the connection")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.setup:
        try:
            return setup(a.setup.strip())
        except ValueError as exc:
            print(exc)
            return 1
    from core.mcp import clients
    if a.remove:
        print(f"{a.remove} is shut out." if clients.remove(a.remove) else f"No app is called {a.remove}.")
        return 0
    if a.apps:
        print("\n".join(f"{n}, since {x.get('since')}" for n, x in clients.every().items()) or "No app is connected.")
        return 0
    if a.test:
        return test()
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8", newline="\n")                                          # type: ignore[union-attr]
    answers = sys.stdout
    sys.stdout = sys.stderr                                                                         # a stray print would break the connection

    def out(text: str) -> None:
        """Write an answer.

        Args:
            text (str): The line.
        """
        answers.write(text)
        answers.flush()
    serve(sys.stdin, out, address(), os.environ.get("HESTIA_MCP_KEY", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
