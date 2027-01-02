"""
core/mcp_client.py

Uses tools from other programs through the Model Context Protocol. You list the servers; Hestia starts or calls them, asks
what they can do, and uses a tool when you ask for it.

    mcp:
      servers:
        files: {command: [npx, -y, "@modelcontextprotocol/server-filesystem", "D:/Papers"], read_only: [read_file, list_directory]}
        remote: {url: "https://example.com/mcp", headers: {Authorization: "vault:remote-token"}, tools: [search]}

Only tools named under ``read_only`` run without your yes. ``tools`` limits which ones are seen at all. What a tool returns,
and how it describes itself, is treated as text from outside (``core/untrusted.py``).
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from core.untrusted import clean

logger = logging.getLogger(__name__)
VERSION = "2025-06-18"
NEWEST = "2026-07-28"                                                  # has no handshake: every message says who asks
_META = {"io.modelcontextprotocol/protocolVersion": NEWEST, "io.modelcontextprotocol/clientInfo": {"name": "Hestia", "version": "1"}, "io.modelcontextprotocol/clientCapabilities": {}}


class MCPError(RuntimeError):
    """A server doesn't answer or refuses."""


class _Program:
    """A server that runs here and talks over its input and output."""

    def __init__(self, command: list[str], env: Optional[dict] = None) -> None:
        """Start it.

        Args:
            command (list[str]): The program and its arguments.
            env (Optional[dict]): Extra environment variables. Hestia's own secrets are not passed on. Optional.
        """
        keep = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "TEMP", "TMP", "LANG", "PATHEXT", "COMSPEC", "PROGRAMFILES")}
        import shutil
        exe = shutil.which(command[0]) or command[0]
        self._p = subprocess.Popen([exe, *map(str, command[1:])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={**keep, **{k: str(v) for k, v in (env or {}).items()}}, text=True, encoding="utf-8", bufsize=1)
        self._in: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, name="hestia-mcp", daemon=True).start()

    def _read(self) -> None:
        """Collect what it prints."""
        for line in self._p.stdout or []:
            try:
                self._in.put(json.loads(line))
            except ValueError:
                continue
        self._in.put(None)

    def send(self, msg: dict, timeout: float) -> Optional[dict]:
        """Send a message and wait for its answer.

        Args:
            msg (dict): The message.
            timeout (float): Seconds.

        Returns:
            Optional[dict]: The answer; None for a message without a number.

        Raises:
            MCPError: When it is gone or too slow.
        """
        try:
            assert self._p.stdin is not None
            self._p.stdin.write(json.dumps(msg) + "\n")
            self._p.stdin.flush()
        except OSError as exc:
            raise MCPError("the program has stopped") from exc
        while "id" in msg:
            try:
                got = self._in.get(timeout=timeout)
            except queue.Empty:
                raise MCPError("it doesn't answer") from None
            if got is None:
                raise MCPError("the program has stopped")
            if got.get("id") == msg["id"] and "method" not in got:
                return got
        return None

    def close(self) -> None:
        """End the program."""
        self._p.terminate()


class _Web:
    """A server on the network."""

    def __init__(self, url: str, headers: Optional[dict] = None, opener: Optional[Callable] = None) -> None:
        """Remember where it is.

        Args:
            url (str): Its address.
            headers (Optional[dict]): Sent with every message. Optional.
            opener (Optional[Callable]): Sends a request. Optional.
        """
        self._url, self._head, self._open, self._session = url, headers or {}, opener or urllib.request.urlopen, ""

    def send(self, msg: dict, timeout: float) -> Optional[dict]:
        """Send a message and read the answer.

        Args:
            msg (dict): The message.
            timeout (float): Seconds.

        Returns:
            Optional[dict]: The answer.

        Raises:
            MCPError: When it can't be reached.
        """
        head = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": VERSION, **self._head, **({"Mcp-Session-Id": self._session} if self._session else {})}
        p = msg.get("params") or {}
        if "_meta" in p:
            named = p.get("name") or p.get("uri")
            head.update({"MCP-Protocol-Version": NEWEST, "Mcp-Method": msg["method"], **({"Mcp-Name": str(named)} if named else {})})
        try:
            with self._open(urllib.request.Request(self._url, json.dumps(msg).encode(), head), timeout=timeout) as r:
                self._session = r.headers.get("Mcp-Session-Id") or self._session
                if "id" not in msg:
                    return None
                if "event-stream" in (r.headers.get("Content-Type") or ""):
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if line.startswith("data:"):
                            got = json.loads(line[5:])
                            if got.get("id") == msg["id"]:
                                return got
                    raise MCPError("it closed without an answer")
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:                            # a refusal may carry its reason
            try:
                got = json.loads(exc.read().decode())
            except (OSError, ValueError):
                got = None
            if isinstance(got, dict) and isinstance(got.get("error"), dict):
                return got
            raise MCPError(f"it refused ({exc.code})") from exc
        except (OSError, ValueError) as exc:
            raise MCPError(f"it can't be reached ({type(exc).__name__})") from exc

    def close(self) -> None:
        """Nothing to end."""


class MCP:
    """Every server you set up."""

    def __init__(self, servers: Optional[dict], timeout: float = 60.0) -> None:
        """Read the list; a server is started when it is first needed.

        Args:
            servers (Optional[dict]): Name to settings. Optional.
            timeout (float): Seconds for each answer. Defaults to ``60.0``.
        """
        self.servers, self._timeout = dict(servers or {}), timeout
        self._lines: dict[str, Any] = {}
        self._tools: dict[str, list[dict]] = {}
        self._new: set[str] = set()                                     # servers that speak the newest version only
        self._n, self._lock = 0, threading.RLock()

    def _call(self, name: str, method: str, params: Optional[dict] = None) -> dict:
        """Send a request to a server.

        Args:
            name (str): The server.
            method (str): What the other program should do.
            params (Optional[dict]): Its parameters. Optional.

        Returns:
            dict: A dictionary with the details.

        Raises:
            MCPError: When it fails.
        """
        with self._lock:
            line = self._lines.get(name) or self._connect(name)
            self._n += 1
            try:
                got = line.send({"jsonrpc": "2.0", "id": self._n, "method": method, "params": {**(params or {}), **({"_meta": _META} if name in self._new else {})}}, self._timeout) or {}
            except MCPError:
                self._lines.pop(name, None)
                line.close()
                raise
        if got.get("error"):
            raise MCPError(clean(str(got["error"].get("message") or "it refused"))[:200])
        return got.get("result") or {}

    def _connect(self, name: str) -> Any:
        """Start or reach a server.

        Args:
            name (str): The server.

        Returns:
            Any: The connection.

        Raises:
            MCPError: When it can't be started.
        """
        c = self.servers.get(name)
        if not c:
            raise MCPError(f"no server is called {name}")
        try:
            line = _Program(list(c["command"]), c.get("env")) if c.get("command") else _Web(str(c["url"]), c.get("headers"))
        except (OSError, KeyError) as exc:
            raise MCPError(f"{name} can't be started: {exc}") from exc
        self._n += 1
        got = line.send({"jsonrpc": "2.0", "id": self._n, "method": "initialize", "params": {"protocolVersion": VERSION, "capabilities": {}, "clientInfo": {"name": "Hestia", "version": "1"}}}, self._timeout) or {}
        if got.get("error"):
            self._n += 1
            got = line.send({"jsonrpc": "2.0", "id": self._n, "method": "server/discover", "params": {"_meta": _META}}, self._timeout) or {}
            if NEWEST not in ((got.get("result") or {}).get("supportedVersions") or []):
                line.close()
                raise MCPError(f"{name} refused the connection")
            self._new.add(name)
        else:
            self._new.discard(name)
            line.send({"jsonrpc": "2.0", "method": "notifications/initialized"}, self._timeout)
        self._lines[name] = line
        return line

    def tools(self, name: str = "") -> list[dict]:
        """The tools you may use.

        Args:
            name (str): Only of this server. Defaults to all.

        Returns:
            list[dict]: ``server``, ``name``, ``about``, ``inputs`` and ``read_only``; a server that fails is left out.
        """
        out = []
        for s in [name] if name else self.servers:
            if s not in self._tools:
                try:
                    rows, page = [], None
                    while True:
                        got = self._call(s, "tools/list", {"cursor": page} if page else {})
                        rows += got.get("tools") or []
                        page = got.get("nextCursor")
                        if not page or len(rows) > 500:
                            break
                    self._tools[s] = rows
                except MCPError as exc:
                    logger.warning("The MCP server %s: %s", s, exc)
                    if name:
                        raise
                    continue
            c = self.servers[s]
            for t in self._tools[s]:
                if not c.get("tools") or t["name"] in c["tools"]:
                    out.append({"server": s, "name": t["name"], "about": clean(t.get("description") or "")[:200], "inputs": t.get("inputSchema") or {}, "read_only": t["name"] in (c.get("read_only") or [])})
        return out

    def use(self, server: str, tool: str, inputs: dict) -> str:
        """Use a tool.

        Args:
            server (str): The name of the other program.
            tool (str): The name of the tool.
            inputs (dict): Its inputs.

        Returns:
            str: Its text.

        Raises:
            MCPError: When it isn't allowed, inputs are missing, or it fails.
        """
        t = next((x for x in self.tools(server) if x["name"] == tool), None)
        if t is None:
            raise MCPError(f"{server} has no tool {tool} that you allowed")
        missing = [k for k in t["inputs"].get("required") or [] if k not in inputs]
        if missing:
            raise MCPError(f"{tool} also needs {', '.join(missing)}")
        got = self._call(server, "tools/call", {"name": tool, "arguments": inputs})
        text = "\n".join(p.get("text", "") for p in got.get("content") or [] if p.get("type") == "text")
        if got.get("isError"):
            raise MCPError(clean(text)[:300] or "the tool failed")
        return clean(text)[:20000]

    def close(self) -> None:
        """End every connection."""
        for line in self._lines.values():
            line.close()
        self._lines.clear()
