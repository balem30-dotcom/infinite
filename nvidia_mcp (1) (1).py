#!/usr/bin/env python3
"""NVIDIA tool server for Claude (MCP).

Hosted: set NVIDIA_API_KEY and MCP_PATH_TOKEN as environment variables (HOSTED=1).
Local:  pip install "mcp<2" httpx ngrok  then  python nvidia_mcp.py
        (it prompts for your key and, optionally, an ngrok authtoken).
The key is only ever read from the environment or typed into the terminal.
"""
import getpass
import hmac
import json
import os
import pathlib
import secrets
import sys
from urllib.parse import parse_qs

import httpx
import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.responses import JSONResponse, PlainTextResponse, Response

try:
    from mcp.server.transport_security import TransportSecuritySettings
    SECURITY = TransportSecuritySettings(enable_dns_rebinding_protection=False)
except ImportError:
    SECURITY = None

BASE = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = os.environ.get("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct")
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
HOSTED = bool(os.environ.get("HOSTED"))
HERE = pathlib.Path(__file__).resolve().parent


def get_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key and HOSTED:
        sys.exit("NVIDIA_API_KEY is not set. Add it in the host's environment variables.")
    if not key:
        key = getpass.getpass("Paste your NVIDIA API key (hidden): ").strip()
    if not key.startswith("nvapi-"):
        sys.exit("That doesn't look like an NVIDIA key (it should start with nvapi-).")
    return key


def get_path_token() -> str:
    """Secret key in the link (?key=...), so only people who know the full link can use the tools."""
    env = os.environ.get("MCP_PATH_TOKEN", "").strip()
    if env:
        return env
    f = HERE / ".mcp_path"
    if f.exists():
        return f.read_text().strip()
    token = secrets.token_urlsafe(24)
    f.write_text(token)
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass
    return token


KEY = get_key()
TOKEN = get_path_token()

kwargs = dict(host=HOST, port=PORT, streamable_http_path="/mcp", stateless_http=True)
if SECURITY is not None:
    kwargs["transport_security"] = SECURITY
mcp = FastMCP("nvidia", **kwargs)


def probe_response(body: bytes):
    """Harmless answer for callers without the key (e.g. the host's health check): no tools."""
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        data = {}
    msgs = data if isinstance(data, list) else [data]
    out = []
    for m in msgs:
        if not isinstance(m, dict) or "id" not in m:
            continue
        method = m.get("method")
        if method == "initialize":
            result = {"protocolVersion": (m.get("params") or {}).get("protocolVersion", "2025-03-26"),
                      "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "nvidia", "version": "1.0"}}
        elif method == "tools/list":
            result = {"tools": []}
        else:
            result = {}
        out.append({"jsonrpc": "2.0", "id": m["id"], "result": result})
    if not out:
        return Response(status_code=202)
    return JSONResponse(out if isinstance(data, list) else out[0])


class Gate:
    """Only requests to /mcp?key=<secret> reach the real tools."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        if path in ("/", "/health"):
            return await PlainTextResponse("ok")(scope, receive, send)
        if path == "/mcp":
            q = parse_qs(scope.get("query_string", b"").decode())
            given = (q.get("key") or [""])[0]
            if hmac.compare_digest(given.encode(), TOKEN.encode()):
                return await self.app(scope, receive, send)
            if scope["method"] == "POST":
                body = b""
                while True:
                    msg = await receive()
                    body += msg.get("body", b"")
                    if not msg.get("more_body"):
                        break
                return await probe_response(body)(scope, receive, send)
            return await PlainTextResponse("ok")(scope, receive, send)
        return await PlainTextResponse("not found", status_code=404)(scope, receive, send)


@mcp.tool()
async def ask_nvidia(prompt: str, model: str = "", system: str = "",
                     max_tokens: int = 1024, temperature: float = 0.6) -> str:
    """Send a prompt to a model on NVIDIA's API catalog and return its reply.
    Leave model blank for the default; use list_nvidia_models to see options."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = {"model": model or DEFAULT_MODEL, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature}
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{BASE}/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {KEY}"})
    if r.status_code != 200:
        return f"NVIDIA API error {r.status_code}: {r.text[:500]}"
    return r.json()["choices"][0]["message"]["content"]


@mcp.tool()
async def list_nvidia_models(contains: str = "", limit: int = 50) -> str:
    """List model IDs available on NVIDIA's API catalog, optionally filtered by a substring."""
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(f"{BASE}/models", headers={"Authorization": f"Bearer {KEY}"})
    if r.status_code != 200:
        return f"NVIDIA API error {r.status_code}: {r.text[:500]}"
    ids = sorted(m["id"] for m in r.json().get("data", []))
    if contains:
        ids = [i for i in ids if contains.lower() in i.lower()]
    return "\n".join(ids[:limit]) or "No models matched."


_listener = None  # keep a reference so a local tunnel stays open


def start_tunnel():
    global _listener
    if HOSTED:
        return None
    try:
        import ngrok
    except ImportError:
        return None
    token = os.environ.get("NGROK_AUTHTOKEN") or getpass.getpass(
        "Paste your ngrok authtoken (hidden, Enter to skip): ").strip()
    if not token:
        return None
    opts = {"authtoken": token}
    if os.environ.get("NGROK_DOMAIN"):
        opts["domain"] = os.environ["NGROK_DOMAIN"]
    try:
        _listener = ngrok.forward(PORT, **opts)
        return _listener.url()
    except Exception as e:  # noqa: BLE001
        print(f"Could not start the ngrok tunnel: {e}")
        return None


if __name__ == "__main__":
    if HOSTED:
        print("Starting NVIDIA tool server (hosted mode).", flush=True)
    else:
        public = start_tunnel()
        print()
        if public:
            print("Add this as a custom connector in Claude (keep it private):")
            print(f"  {public}/mcp?key={TOKEN}")
        else:
            print(f"Server is running locally. In another terminal run: ngrok http {PORT}")
            print("Then add this as a custom connector (keep it private):")
            print(f"  https://<your-ngrok-domain>/mcp?key={TOKEN}")
        print("\nLeave this window open while you use it. Ctrl+C to stop.\n")
    uvicorn.run(Gate(mcp.streamable_http_app()), host=HOST, port=PORT, access_log=False)
