"""
core/mcp/http.py

The address ``/mcp`` of the web page's server, where apps on this computer reach Hestia. Each message is one request with one answer.
"""
from __future__ import annotations

import json
import re
from typing import Any

from core.mcp import clients, protocol
from core.mcp import service as services

_NAMED = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}
_STATUS = {-32601: 404, -32602: 400, -32600: 400, -32022: 400, -32020: 400}


def register(ui: Any) -> None:
    """Add the address.

    Args:
        ui (Any): The web UI.
    """
    from flask import Response, jsonify, request

    from core.device_web import is_local

    def no(code: int, text: str, status: int, number: Any = None) -> Any:
        """Refuse a message.

        Args:
            code (int): The JSON-RPC code.
            text (str): Why.
            status (int): The HTTP status.
            number (Any): The message's id. Optional.

        Returns:
            Any: The response.
        """
        r = jsonify({"jsonrpc": "2.0", "id": number, "error": {"code": code, "message": text}})
        r.status_code = status
        if status == 401:
            r.headers["WWW-Authenticate"] = 'Bearer realm="hestia"'
        return r

    @ui.app.route("/mcp", methods=["GET", "POST", "DELETE"])
    def mcp() -> Any:
        """Answer a message of an app.

        Returns:
            Any: The response.
        """
        if not is_local(ui) or not ui._origin_ok():                                  # also keeps a web page in your browser from calling this
            return no(-32000, "Only apps on this computer may connect", 403)
        if request.method != "POST":                                                 # there are no sessions and no stream to open
            return Response(status=405, headers={"Allow": "POST"})
        m = re.fullmatch(r"Bearer (\S+)", request.headers.get("Authorization") or "")
        name = clients.whose(m[1]) if m else None
        if name is None:
            return no(-32000, "This app isn't connected, or its key has ended. Run scripts/hestia_mcp.py --setup again", 401)
        service = services.service
        if service is None:
            return no(-32000, "Hestia is still starting. Try again in a moment", 503)
        msg = request.get_json(silent=True)
        if not isinstance(msg, dict):
            return no(-32700, "The message isn't JSON", 400)
        new, params = protocol.modern(msg), msg.get("params") or {}
        if new:
            field = _NAMED.get(str(msg.get("method")))
            want = {"MCP-Protocol-Version": params["_meta"]["io.modelcontextprotocol/protocolVersion"], "Mcp-Method": msg.get("method"), **({"Mcp-Name": params.get(field)} if field else {})}
            if odd := [k for k, v in want.items() if request.headers.get(k) != v]:
                return no(-32020, f"The header {odd[0]} is missing or differs from the message", 400, msg.get("id"))
        app = service.app(name)
        out = protocol.answer(msg, lambda tool, args: service.call(app, tool, args), service.access)
        if out is None:
            return Response(status=202)
        r = Response(json.dumps(out, ensure_ascii=False, default=str), mimetype="application/json")
        r.status_code = _STATUS.get((out.get("error") or {}).get("code"), 200) if new else 200
        return r
